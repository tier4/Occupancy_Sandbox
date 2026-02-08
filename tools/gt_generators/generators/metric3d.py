#!/usr/bin/env python
"""
Metric3D depth generator for nuScenes dataset (Standalone version).

Uses Metric3D ViT-Large for monocular depth estimation.
Output: (H, W) float32 depth maps per image.

This is a standalone implementation that doesn't depend on GaussTR or MMDet3D.

IMPORTANT: This implementation applies focal length correction to produce
metric-accurate depth maps, matching the GaussTR Metric3D model behavior.
The correction formula is: depth = raw_depth * (fx * scale / canonical_focal)
where canonical_focal = 1000.0 (the focal length Metric3D was trained with).
"""

import os
import os.path as osp
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import DepthGenerator, run_generator


class Metric3DGenerator(DepthGenerator):
    """Generate Metric3D depth maps for nuScenes images with focal length correction."""

    # Metric3D constants
    INPUT_SIZE = (616, 1064)  # (H, W)
    CANONICAL_FOCAL = 1000.0  # Focal length Metric3D was trained with

    def __init__(self):
        super().__init__(
            name='Metric3D',
            output_dir='/mnt/nvme0/data/nuscenes_metric3d',
            description='Generate Metric3D depth maps for nuScenes (with focal correction)'
        )
        self.input_size = self.INPUT_SIZE
        self.canonical_focal = self.CANONICAL_FOCAL
        self.cam_intrinsics = None  # Will be loaded in get_worker_kwargs

    def add_arguments(self, parser) -> None:
        """Add Metric3D specific arguments."""
        parser.add_argument(
            '--info_files', type=str, nargs='+',
            default=[
                '/mnt/nvme0/data/nuscenes/nuscenes_infos_train.pkl',
                '/mnt/nvme0/data/nuscenes/nuscenes_infos_val.pkl'
            ],
            help='nuScenes info pickle files for camera intrinsics'
        )
        parser.add_argument(
            '--no_focal_correction', action='store_true',
            help='Disable focal length correction (not recommended)'
        )

    def load_camera_intrinsics(self, info_files: list) -> Dict[str, np.ndarray]:
        """
        Load camera intrinsics from nuScenes info files.

        Args:
            info_files: List of paths to nuScenes info pickle files

        Returns:
            Dictionary mapping image filename (stem) to cam2img matrix
        """
        print("Loading camera intrinsics from nuScenes info files...")
        intrinsics = {}

        for info_file in info_files:
            if not osp.exists(info_file):
                print(f"Warning: Info file not found: {info_file}")
                continue

            with open(info_file, 'rb') as f:
                infos = pickle.load(f)

            for sample in infos.get('data_list', []):
                for cam_info in sample.get('images', {}).values():
                    # Extract image filename stem from path
                    img_path = cam_info.get('img_path', '')
                    img_stem = Path(img_path).stem

                    if img_stem and 'cam2img' in cam_info:
                        intrinsics[img_stem] = np.array(cam_info['cam2img'])

        print(f"Loaded intrinsics for {len(intrinsics)} images")
        return intrinsics

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        """Load camera intrinsics and pass to workers."""
        cam_intrinsics = self.load_camera_intrinsics(args.info_files)
        return {
            'cam_intrinsics': cam_intrinsics,
            'use_focal_correction': not args.no_focal_correction
        }

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load Metric3D model on specific GPU."""
        device = torch.device(f'cuda:{gpu_id}')
        torch.cuda.set_device(gpu_id)

        # Load Metric3D via torch.hub
        model = torch.hub.load(
            'yvanyin/metric3d',
            'metric3d_vit_large',
            pretrain=True,
            trust_repo=True
        )
        model = model.to(device)
        model.eval()

        return model, device

    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        cam_intrinsics: Optional[Dict[str, np.ndarray]] = None,
        use_focal_correction: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process a single image to generate depth map with focal length correction.

        This matches the GaussTR Metric3D model behavior:
        1. Scale-based resize to fit within input size (maintaining aspect ratio)
        2. Pad to exact input size
        3. Run inference
        4. Remove padding and resize back to original size
        5. Apply focal length correction: depth *= (fx * scale / canonical_focal)
        """
        # Load image
        img = Image.open(image_path).convert('RGB')
        img_np = np.array(img)
        orig_h, orig_w = img_np.shape[:2]

        # Get image stem for intrinsics lookup
        img_stem = Path(image_path).stem

        # Get focal length for correction
        fx = self.CANONICAL_FOCAL  # Default if no intrinsics available
        if cam_intrinsics and img_stem in cam_intrinsics:
            cam2img = cam_intrinsics[img_stem]
            fx = cam2img[0, 0]

        # Convert to tensor and normalize
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()
        mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std
        img_tensor = img_tensor.unsqueeze(0).to(device)

        # Scale-based resize (matching GaussTR implementation)
        scale = min(self.input_size[0] / orig_h, self.input_size[1] / orig_w)
        img_scaled = F.interpolate(
            img_tensor,
            scale_factor=scale,
            mode='bilinear',
            align_corners=False
        )

        # Calculate padding to reach exact input size
        h, w = img_scaled.shape[2:]
        pad_h = self.input_size[0] - h
        pad_w = self.input_size[1] - w
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]

        # Pad image (F.pad uses [left, right, top, bottom] order)
        img_padded = F.pad(img_scaled, [pad_info[2], pad_info[3], pad_info[0], pad_info[1]])

        # Run inference
        with torch.no_grad():
            pred_depth = model.inference({'input': img_padded})[0]

        # Remove padding
        pred_depth = pred_depth[
            ...,
            pad_info[0]:pred_depth.shape[2] - pad_info[1] if pad_info[1] > 0 else pred_depth.shape[2],
            pad_info[2]:pred_depth.shape[3] - pad_info[3] if pad_info[3] > 0 else pred_depth.shape[3]
        ]

        # Resize back to original size
        pred_depth = F.interpolate(
            pred_depth,
            size=(orig_h, orig_w),
            mode='bilinear',
            align_corners=False
        )

        # Apply focal length correction (matching GaussTR)
        if use_focal_correction:
            canonical_to_real = fx * scale / self.canonical_focal
            pred_depth = pred_depth * canonical_to_real

        # Convert to numpy
        depth = pred_depth.squeeze().cpu().numpy()

        return {'depth': depth}


def main():
    run_generator(Metric3DGenerator)


if __name__ == '__main__':
    main()
