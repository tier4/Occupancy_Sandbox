#!/usr/bin/env python
"""
DA3 (Depth Anything 3) depth generator for nuScenes dataset.

Supports two modes:
- Single-image: Process each image independently (better metric depth)
- Multi-view: Process 6 cameras together with extrinsics

Output: (H, W) float32 depth maps per image.
"""

import os
import os.path as osp
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image
from tqdm import tqdm

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))


class DA3Generator:
    """
    Generate DA3 depth maps for nuScenes.

    This generator has special handling for multi-view processing,
    so it has a custom implementation.
    """

    def __init__(self):
        self.name = 'DA3'
        self.default_output_dir = 'data/nuscenes_da3'
        self.default_data_root = 'data/nuscenes'

    def load_nuscenes_data(
        self,
        ann_file: str,
        image_dir: str,
        save_dir: str = None,
        skip_existing: bool = True,
        single_mode: bool = False
    ) -> Tuple[List, Dict]:
        """Load nuScenes metadata and return samples with camera parameters."""
        with open(ann_file, 'rb') as f:
            data = pickle.load(f)

        samples = []
        metadata = {}
        skipped = 0

        for sample in data['data_list']:
            ego2global = np.array(sample['ego2global'], dtype=np.float32)
            sample_paths = []
            sample_valid = True

            for cam_name, cam_info in sample['images'].items():
                img_filename = osp.basename(cam_info['img_path']).replace('.jpg', '')
                image_path = osp.join(image_dir, cam_name, f"{img_filename}.jpg")

                if not osp.exists(image_path):
                    sample_valid = False
                    continue

                # Store metadata
                cam2ego = np.array(cam_info['cam2ego'], dtype=np.float32)
                cam2world = ego2global @ cam2ego
                world2cam = np.linalg.inv(cam2world)

                metadata[img_filename] = {
                    'intrinsics': np.array(cam_info['cam2img'], dtype=np.float32),
                    'extrinsics': world2cam,
                    'cam_name': cam_name,
                }

                if single_mode:
                    if skip_existing and save_dir:
                        save_path = osp.join(save_dir, f'{img_filename}.npy')
                        if osp.exists(save_path):
                            skipped += 1
                            continue
                    samples.append(image_path)
                else:
                    sample_paths.append(image_path)

            if not single_mode and sample_valid and len(sample_paths) == 6:
                if skip_existing and save_dir:
                    all_exist = all(
                        osp.exists(osp.join(save_dir, osp.basename(p).replace('.jpg', '.npy')))
                        for p in sample_paths
                    )
                    if all_exist:
                        skipped += 1
                        continue
                samples.append(sorted(sample_paths))

        print(f"Loaded {len(samples)} {'images' if single_mode else 'samples'} to process")
        if skip_existing:
            print(f"Skipped {skipped} (already exist)")
        return samples, metadata

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load DA3 model on specific GPU."""
        import sys
        import logging
        sys.path.insert(0, '/mnt/nvme3/depth-anything-3/src')

        import warnings
        warnings.filterwarnings('ignore')
        logging.getLogger().setLevel(logging.ERROR)

        from depth_anything_3.api import DepthAnything3

        device = torch.device(f'cuda:{gpu_id}')
        if gpu_id == 0:
            print(f"Loading DA3 model...")

        model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
        model = model.to(device=device)
        model.eval()

        if gpu_id == 0:
            print("Model loaded!")
        return model, device

    def process_single_image(
        self,
        model: Any,
        img_path: str,
        metadata: Dict,
        save_dir: str,
        process_res: int = 1600,
        use_intrinsics: bool = True
    ) -> None:
        """Process single image."""
        img_filename = osp.basename(img_path).replace('.jpg', '')

        pil_img = Image.open(img_path)
        orig_w, orig_h = pil_img.size
        img = np.array(pil_img)

        intrinsics = None
        if use_intrinsics and img_filename in metadata:
            intrinsics = metadata[img_filename]['intrinsics'][:3, :3][np.newaxis]

        with torch.no_grad():
            prediction = model.inference(
                [img],
                extrinsics=None,
                intrinsics=intrinsics,
                process_res=process_res,
                process_res_method='upper_bound_resize'
            )

        depth = prediction.depth[0]
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
        depth_resized = torch.nn.functional.interpolate(
            depth_tensor, size=(orig_h, orig_w), mode='bilinear', align_corners=False
        ).squeeze().numpy()

        save_path = osp.join(save_dir, f'{img_filename}.npy')
        np.save(save_path, depth_resized.astype(np.float32))

    def process_multiview(
        self,
        model: Any,
        sample_paths: List[str],
        metadata: Dict,
        save_dir: str,
        process_res: int = 1600
    ) -> None:
        """Process 6-camera sample together."""
        images = []
        original_sizes = []
        intrinsics_list = []
        extrinsics_list = []

        for img_path in sample_paths:
            pil_img = Image.open(img_path)
            original_sizes.append(pil_img.size)
            images.append(np.array(pil_img))

            img_filename = osp.basename(img_path).replace('.jpg', '')
            if img_filename in metadata:
                cam_data = metadata[img_filename]
                intrinsics_list.append(cam_data['intrinsics'][:3, :3])
                extrinsics_list.append(cam_data['extrinsics'])
            else:
                intrinsics_list.append(None)
                extrinsics_list.append(None)

        if all(i is not None for i in intrinsics_list):
            intrinsics = np.stack(intrinsics_list, axis=0)
            extrinsics = np.stack(extrinsics_list, axis=0)
        else:
            intrinsics = None
            extrinsics = None

        with torch.no_grad():
            prediction = model.inference(
                images,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                align_to_input_ext_scale=False,
                process_res=process_res,
                process_res_method='upper_bound_resize'
            )

        depths = prediction.depth
        for path, depth, orig_size in zip(sample_paths, depths, original_sizes):
            orig_w, orig_h = orig_size
            depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
            depth_resized = torch.nn.functional.interpolate(
                depth_tensor, size=(orig_h, orig_w), mode='bilinear', align_corners=False
            ).squeeze().numpy()

            img_filename = osp.basename(path).replace('.jpg', '')
            save_path = osp.join(save_dir, f'{img_filename}.npy')
            np.save(save_path, depth_resized.astype(np.float32))

    def worker(
        self,
        rank: int,
        world_size: int,
        all_samples: List,
        metadata: Dict,
        save_dir: str,
        single_mode: bool,
        process_res: int,
        use_intrinsics: bool
    ) -> None:
        """Worker function for each GPU."""
        torch.cuda.set_device(rank)
        model, device = self.load_model(rank)

        gpu_samples = all_samples[rank::world_size]
        mode_str = "single-image" if single_mode else "multi-view"
        print(f"[GPU {rank}] Processing {len(gpu_samples)} {'images' if single_mode else 'samples'} ({mode_str})")

        iterator = tqdm(gpu_samples, desc=f"GPU {rank}") if rank == 0 else gpu_samples

        for sample in iterator:
            try:
                if single_mode:
                    self.process_single_image(model, sample, metadata, save_dir, process_res, use_intrinsics)
                else:
                    self.process_multiview(model, sample, metadata, save_dir, process_res)
            except Exception as e:
                print(f"[GPU {rank}] Error: {e}")
                continue

    def run(
        self,
        data_root: str = None,
        save_dir: str = None,
        splits: List[str] = None,
        num_gpus: int = 8,
        single_mode: bool = False,
        skip_existing: bool = True,
        process_res: int = 1600,
        use_intrinsics: bool = True
    ) -> None:
        """Run the generator."""
        if data_root is None:
            data_root = self.default_data_root
        if save_dir is None:
            save_dir = self.default_output_dir
        if splits is None:
            splits = ['nuscenes_infos_train.pkl', 'nuscenes_infos_val.pkl']

        os.makedirs(save_dir, exist_ok=True)

        world_size = min(torch.cuda.device_count(), num_gpus)

        print(f"{'='*70}")
        print(f"{self.name} Generator")
        print(f"{'='*70}")
        print(f"Mode: {'SINGLE-IMAGE' if single_mode else 'MULTI-VIEW'}")
        print(f"GPUs: {world_size}")
        print(f"Output: {save_dir}")
        print(f"Process resolution: {process_res}")
        print(f"{'='*70}")

        for split_file in splits:
            ann_file = osp.join(data_root, split_file)
            if not osp.exists(ann_file):
                print(f"Warning: {ann_file} not found, skipping...")
                continue

            print(f"\nProcessing {split_file}...")

            image_dir = osp.join(data_root, 'samples')
            all_samples, metadata = self.load_nuscenes_data(
                ann_file, image_dir, save_dir, skip_existing, single_mode
            )

            if len(all_samples) == 0:
                continue

            if world_size > 1:
                mp.spawn(
                    self.worker,
                    args=(world_size, all_samples, metadata, save_dir,
                          single_mode, process_res, use_intrinsics),
                    nprocs=world_size,
                    join=True
                )
            else:
                self.worker(0, 1, all_samples, metadata, save_dir,
                           single_mode, process_res, use_intrinsics)

        print(f"\nDone! Depth maps saved to: {save_dir}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate DA3 depth maps')
    parser.add_argument('--data_root', type=str, default='data/nuscenes')
    parser.add_argument('--output_dir', type=str, default='data/nuscenes_da3')
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--single', action='store_true',
                        help='Single-image mode (better metric depth)')
    parser.add_argument('--no_skip_existing', action='store_true')
    parser.add_argument('--process_res', type=int, default=1600)
    parser.add_argument('--no_intrinsics', action='store_true')
    parser.add_argument('--splits', type=str, nargs='+',
                        default=['nuscenes_infos_train.pkl', 'nuscenes_infos_val.pkl'])
    args = parser.parse_args()

    generator = DA3Generator()
    generator.run(
        data_root=args.data_root,
        save_dir=args.output_dir,
        splits=args.splits,
        num_gpus=args.num_gpus,
        single_mode=args.single,
        skip_existing=not args.no_skip_existing,
        process_res=args.process_res,
        use_intrinsics=not args.no_intrinsics
    )


if __name__ == '__main__':
    main()
