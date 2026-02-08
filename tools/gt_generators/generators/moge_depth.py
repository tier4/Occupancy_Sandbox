#!/usr/bin/env python
"""
MoGe (Monocular Geometry Estimation) depth generator for nuScenes dataset.

Uses Microsoft's MoGe-2 model (Ruicheng/moge-2-vitl-normal) for metric depth estimation.
This is the largest, newest MoGe model with 331M parameters, supporting:
- Metric scale depth estimation
- Normal map estimation
- Camera intrinsics estimation

Output: (H, W) float32 depth maps per image.

Reference: https://github.com/microsoft/MoGe
"""

import os
import os.path as osp
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image
from tqdm import tqdm

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))


# Default model name - the largest, newest MoGe model
DEFAULT_MODEL = "Ruicheng/moge-2-vitl-normal"


class MoGeGenerator:
    """
    Generate MoGe depth maps for nuScenes.

    Uses Microsoft's MoGe-2 ViT-L model with normal estimation.
    This generator follows the same pattern as DA3Generator and UniDepthGenerator.
    """

    def __init__(self):
        self.name = 'MoGe'
        self.default_output_dir = 'data/nuscenes_moge'
        self.default_data_root = 'data/nuscenes'
        self.default_model = DEFAULT_MODEL

    def load_nuscenes_data(
        self,
        ann_file: str,
        image_dir: str,
        save_dir: str = None,
        skip_existing: bool = True
    ) -> Tuple[List[str], Dict]:
        """Load nuScenes metadata and return image paths with intrinsics."""
        with open(ann_file, 'rb') as f:
            data = pickle.load(f)

        image_paths = []
        metadata = {}
        skipped = 0

        for sample in data['data_list']:
            for cam_name, cam_info in sample['images'].items():
                img_filename = osp.basename(cam_info['img_path']).replace('.jpg', '')
                image_path = osp.join(image_dir, cam_name, f"{img_filename}.jpg")

                if not osp.exists(image_path):
                    continue

                # Skip if output exists
                if skip_existing and save_dir:
                    save_path = osp.join(save_dir, f'{img_filename}.npy')
                    if osp.exists(save_path):
                        skipped += 1
                        continue

                # Store intrinsics (MoGe can estimate its own, but providing GT helps)
                intrinsics = np.array(cam_info['cam2img'], dtype=np.float32)[:3, :3]
                metadata[img_filename] = {'intrinsics': intrinsics}
                image_paths.append(image_path)

        print(f"Loaded {len(image_paths)} images to process")
        if skip_existing:
            print(f"Skipped {skipped} (already exist)")
        return image_paths, metadata

    def load_model(self, gpu_id: int, model_name: str) -> Tuple[Any, torch.device]:
        """Load MoGe model on specific GPU."""
        from moge.model.v2 import MoGeModel

        device = torch.device(f'cuda:{gpu_id}')
        if gpu_id == 0:
            print(f"Loading MoGe model: {model_name}")

        model = MoGeModel.from_pretrained(model_name)
        model = model.to(device)
        model.eval()

        if gpu_id == 0:
            print("Model loaded!")
        return model, device

    def process_single_image(
        self,
        model: Any,
        device: torch.device,
        img_path: str,
        metadata: Dict,
        save_dir: str,
        save_normals: bool = False,
        save_points: bool = False,
        use_intrinsics: bool = True
    ) -> None:
        """
        Process single image and save depth map.

        Args:
            model: MoGe model
            device: CUDA device
            img_path: Path to input image
            metadata: Dict with camera intrinsics
            save_dir: Output directory
            save_normals: Also save normal maps (separate file)
            save_points: Also save point maps (separate file)
            use_intrinsics: Use camera intrinsics to compute FOV for better metric depth
        """
        import math

        img_filename = osp.basename(img_path).replace('.jpg', '')

        # Load image
        pil_img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = pil_img.size

        # Convert to tensor (MoGe expects [C, H, W] float tensor, values in [0, 1])
        img_array = np.array(pil_img)
        img_tensor = torch.tensor(
            img_array / 255.0,
            dtype=torch.float32,
            device=device
        ).permute(2, 0, 1)  # [H, W, C] -> [C, H, W]

        # Compute FOV from intrinsics if available
        # MoGe uses fov_x (horizontal field of view in degrees)
        fov_x = None
        if use_intrinsics and img_filename in metadata:
            intrinsics = metadata[img_filename]['intrinsics']
            fx = intrinsics[0, 0]  # Focal length in pixels
            # FOV = 2 * atan(width / (2 * fx))
            fov_x = 2 * math.degrees(math.atan(orig_w / (2 * fx)))

        # Run inference
        # apply_mask=False prevents inf values in output
        with torch.no_grad():
            output = model.infer(
                img_tensor,
                fov_x=fov_x,
                apply_mask=False  # Important: prevents inf values
            )

        # Extract depth map - MoGe output["depth"] is (H, W) tensor
        depth = output["depth"]

        # Ensure we're working with numpy
        if isinstance(depth, torch.Tensor):
            depth_np = depth.cpu().numpy()
        else:
            depth_np = depth

        # Resize to original resolution if needed
        if depth_np.shape != (orig_h, orig_w):
            depth_tensor = torch.from_numpy(depth_np).unsqueeze(0).unsqueeze(0).float()
            depth_resized = torch.nn.functional.interpolate(
                depth_tensor, size=(orig_h, orig_w), mode='bilinear', align_corners=False
            ).squeeze().numpy()
        else:
            depth_resized = depth_np

        # Save depth map
        save_path = osp.join(save_dir, f'{img_filename}.npy')
        np.save(save_path, depth_resized.astype(np.float32))

        # Optionally save normals
        if save_normals and "normal" in output:
            normal = output["normal"]
            if isinstance(normal, torch.Tensor):
                normal_np = normal.cpu().numpy()
            else:
                normal_np = normal

            # Normal maps are (H, W, 3) - resize if needed
            if normal_np.shape[:2] != (orig_h, orig_w):
                # Transpose to (3, H, W) for interpolation
                normal_tensor = torch.from_numpy(normal_np).permute(2, 0, 1).unsqueeze(0).float()
                normal_resized = torch.nn.functional.interpolate(
                    normal_tensor, size=(orig_h, orig_w), mode='bilinear', align_corners=False
                ).squeeze().permute(1, 2, 0).numpy()
            else:
                normal_resized = normal_np

            normal_path = osp.join(save_dir, f'{img_filename}_normal.npy')
            np.save(normal_path, normal_resized.astype(np.float32))

        # Optionally save point maps
        if save_points and "points" in output:
            points = output["points"]
            if isinstance(points, torch.Tensor):
                points_np = points.cpu().numpy()
            else:
                points_np = points

            # Point maps are (H, W, 3) - resize if needed
            if points_np.shape[:2] != (orig_h, orig_w):
                points_tensor = torch.from_numpy(points_np).permute(2, 0, 1).unsqueeze(0).float()
                points_resized = torch.nn.functional.interpolate(
                    points_tensor, size=(orig_h, orig_w), mode='bilinear', align_corners=False
                ).squeeze().permute(1, 2, 0).numpy()
            else:
                points_resized = points_np

            points_path = osp.join(save_dir, f'{img_filename}_points.npy')
            np.save(points_path, points_resized.astype(np.float32))

    def worker(
        self,
        rank: int,
        world_size: int,
        all_image_paths: List[str],
        metadata: Dict,
        save_dir: str,
        model_name: str,
        save_normals: bool,
        save_points: bool,
        use_intrinsics: bool
    ) -> None:
        """Worker function for each GPU."""
        torch.cuda.set_device(rank)
        model, device = self.load_model(rank, model_name)

        # Strided distribution
        gpu_images = all_image_paths[rank::world_size]
        print(f"[GPU {rank}] Processing {len(gpu_images)} images")

        iterator = tqdm(gpu_images, desc=f"GPU {rank}", position=rank) if rank == 0 else gpu_images

        for img_path in iterator:
            try:
                self.process_single_image(
                    model, device, img_path, metadata, save_dir,
                    save_normals=save_normals, save_points=save_points,
                    use_intrinsics=use_intrinsics
                )
            except Exception as e:
                print(f"[GPU {rank}] Error processing {img_path}: {e}")
                import traceback
                traceback.print_exc()
                continue

    def run(
        self,
        data_root: str = None,
        save_dir: str = None,
        splits: List[str] = None,
        num_gpus: int = 8,
        skip_existing: bool = True,
        model_name: str = None,
        max_images: int = None,
        save_normals: bool = False,
        save_points: bool = False,
        use_intrinsics: bool = True
    ) -> None:
        """Run the generator."""
        if data_root is None:
            data_root = self.default_data_root
        if save_dir is None:
            save_dir = self.default_output_dir
        if splits is None:
            splits = ['nuscenes_infos_train.pkl', 'nuscenes_infos_val.pkl']
        if model_name is None:
            model_name = self.default_model

        os.makedirs(save_dir, exist_ok=True)

        available_gpus = torch.cuda.device_count()
        world_size = min(num_gpus, available_gpus)

        if world_size == 0:
            print("ERROR: No CUDA GPUs available!")
            return

        print(f"{'='*70}")
        print(f"{self.name} Generator")
        print(f"{'='*70}")
        print(f"Model: {model_name}")
        print(f"GPUs: {world_size}")
        print(f"Output: {save_dir}")
        print(f"Use intrinsics (FOV): {use_intrinsics}")
        print(f"Save normals: {save_normals}")
        print(f"Save points: {save_points}")
        print(f"{'='*70}")

        for split_file in splits:
            ann_file = osp.join(data_root, split_file)
            if not osp.exists(ann_file):
                print(f"Warning: {ann_file} not found, skipping...")
                continue

            print(f"\nProcessing {split_file}...")

            image_dir = osp.join(data_root, 'samples')
            all_image_paths, metadata = self.load_nuscenes_data(
                ann_file, image_dir, save_dir, skip_existing
            )

            if len(all_image_paths) == 0:
                print(f"No images to process for {split_file}")
                continue

            # Apply max_images limit
            if max_images is not None:
                all_image_paths = all_image_paths[:max_images]
                filenames_to_process = set(osp.basename(p).replace('.jpg', '') for p in all_image_paths)
                metadata = {k: v for k, v in metadata.items() if k in filenames_to_process}
                print(f"Limited to {max_images} images")

            print(f"Processing {len(all_image_paths)} images")

            if world_size > 1:
                mp.spawn(
                    self.worker,
                    args=(world_size, all_image_paths, metadata, save_dir,
                          model_name, save_normals, save_points, use_intrinsics),
                    nprocs=world_size,
                    join=True
                )
            else:
                self.worker(0, 1, all_image_paths, metadata, save_dir,
                           model_name, save_normals, save_points, use_intrinsics)

        print(f"\nDone! Depth maps saved to: {save_dir}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate MoGe depth maps')
    parser.add_argument('--data_root', type=str, default='data/nuscenes',
                        help='Path to nuScenes data root')
    parser.add_argument('--output_dir', type=str, default='data/nuscenes_moge',
                        help='Output directory for depth maps')
    parser.add_argument('--num_gpus', type=int, default=8,
                        help='Number of GPUs to use')
    parser.add_argument('--no_skip_existing', action='store_true',
                        help='Process all images even if output exists')
    parser.add_argument('--model_name', type=str, default=DEFAULT_MODEL,
                        help='HuggingFace model name (default: Ruicheng/moge-2-vitl-normal)')
    parser.add_argument('--max_images', type=int, default=None,
                        help='Maximum images to process (for testing)')
    parser.add_argument('--save_normals', action='store_true',
                        help='Also save normal maps (_normal.npy)')
    parser.add_argument('--save_points', action='store_true',
                        help='Also save point maps (_points.npy)')
    parser.add_argument('--no_intrinsics', action='store_true',
                        help='Disable using camera intrinsics to compute FOV')
    parser.add_argument('--splits', type=str, nargs='+',
                        default=['nuscenes_infos_train.pkl', 'nuscenes_infos_val.pkl'],
                        help='Data splits to process')
    args = parser.parse_args()

    generator = MoGeGenerator()
    generator.run(
        data_root=args.data_root,
        save_dir=args.output_dir,
        splits=args.splits,
        num_gpus=args.num_gpus,
        skip_existing=not args.no_skip_existing,
        model_name=args.model_name,
        max_images=args.max_images,
        save_normals=args.save_normals,
        save_points=args.save_points,
        use_intrinsics=not args.no_intrinsics
    )


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
