#!/usr/bin/env python
"""
UniDepth V2 depth generator for nuScenes dataset.

Uses UniDepthV2-ViT-L for metric depth estimation with camera intrinsics.
Output: (H, W) float32 depth maps per image.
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


class UniDepthGenerator:
    """Generate UniDepth V2 depth maps for nuScenes."""

    def __init__(self):
        self.name = 'UniDepth'
        self.default_output_dir = 'data/nuscenes_unidepth'
        self.default_data_root = 'data/nuscenes'
        self.default_model = 'lpiccinelli/unidepth-v2-vitl14'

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

                # Store intrinsics
                intrinsics = np.array(cam_info['cam2img'], dtype=np.float32)[:3, :3]
                metadata[img_filename] = {'intrinsics': intrinsics}
                image_paths.append(image_path)

        print(f"Loaded {len(image_paths)} images to process")
        if skip_existing:
            print(f"Skipped {skipped} (already exist)")
        return image_paths, metadata

    def load_model(self, gpu_id: int, model_name: str) -> Tuple[Any, torch.device]:
        """Load UniDepth model on specific GPU."""
        from unidepth.models import UniDepthV2

        device = torch.device(f'cuda:{gpu_id}')
        if gpu_id == 0:
            print(f"Loading UniDepth model: {model_name}")

        model = UniDepthV2.from_pretrained(model_name)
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
        use_intrinsics: bool = True
    ) -> None:
        """Process single image and save depth map."""
        from unidepth.utils.camera import Pinhole

        img_filename = osp.basename(img_path).replace('.jpg', '')

        pil_img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = pil_img.size
        rgb = torch.from_numpy(np.array(pil_img)).permute(2, 0, 1)

        # Get camera intrinsics
        camera = None
        if use_intrinsics and img_filename in metadata:
            K = torch.from_numpy(metadata[img_filename]['intrinsics']).float()
            camera = Pinhole(K=K)

        # Run inference
        with torch.no_grad():
            if camera is not None:
                predictions = model.infer(rgb, camera)
            else:
                predictions = model.infer(rgb)

        depth = predictions["depth"]

        # Squeeze to 2D
        while depth.dim() > 2:
            depth = depth.squeeze(0)
        depth_np = depth.cpu().numpy()

        # Resize to original resolution
        if depth_np.shape != (orig_h, orig_w):
            depth_tensor = torch.from_numpy(depth_np).unsqueeze(0).unsqueeze(0).float()
            depth_resized = torch.nn.functional.interpolate(
                depth_tensor, size=(orig_h, orig_w), mode='bilinear', align_corners=False
            ).squeeze().numpy()
        else:
            depth_resized = depth_np

        save_path = osp.join(save_dir, f'{img_filename}.npy')
        np.save(save_path, depth_resized.astype(np.float32))

    def worker(
        self,
        rank: int,
        world_size: int,
        all_image_paths: List[str],
        metadata: Dict,
        save_dir: str,
        model_name: str,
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
                self.process_single_image(model, device, img_path, metadata, save_dir, use_intrinsics)
            except Exception as e:
                print(f"[GPU {rank}] Error processing {img_path}: {e}")
                continue

    def run(
        self,
        data_root: str = None,
        save_dir: str = None,
        splits: List[str] = None,
        num_gpus: int = 8,
        skip_existing: bool = True,
        use_intrinsics: bool = True,
        model_name: str = None,
        max_images: int = None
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
        print(f"Use intrinsics: {use_intrinsics}")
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
                    args=(world_size, all_image_paths, metadata, save_dir, model_name, use_intrinsics),
                    nprocs=world_size,
                    join=True
                )
            else:
                self.worker(0, 1, all_image_paths, metadata, save_dir, model_name, use_intrinsics)

        print(f"\nDone! Depth maps saved to: {save_dir}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate UniDepth V2 depth maps')
    parser.add_argument('--data_root', type=str, default='data/nuscenes')
    parser.add_argument('--output_dir', type=str, default='data/nuscenes_unidepth')
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--no_skip_existing', action='store_true')
    parser.add_argument('--no_intrinsics', action='store_true')
    parser.add_argument('--model_name', type=str, default='lpiccinelli/unidepth-v2-vitl14')
    parser.add_argument('--max_images', type=int, default=None)
    parser.add_argument('--splits', type=str, nargs='+',
                        default=['nuscenes_infos_train.pkl', 'nuscenes_infos_val.pkl'])
    args = parser.parse_args()

    generator = UniDepthGenerator()
    generator.run(
        data_root=args.data_root,
        save_dir=args.output_dir,
        splits=args.splits,
        num_gpus=args.num_gpus,
        skip_existing=not args.no_skip_existing,
        use_intrinsics=not args.no_intrinsics,
        model_name=args.model_name,
        max_images=args.max_images
    )


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
