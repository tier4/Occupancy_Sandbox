#!/usr/bin/env python
"""
DA3 (Depth Anything 3) depth generator for T4 datasets.

Multi-view processing: All 6 cameras are processed together in one forward pass.

Input structure:
    Annotation: /mnt/nvme2/T4_processed/t4_infos_train.pkl
    Images: /mnt/nvme2/T4_datasets/{chunk}/t4_datasets/{scene}/data/{CAM}/{NNNNN}.jpg

Output structure:
    /mnt/nvme2/T4_datasets_da3_depth/{chunk}/{CAM}/{frame_id}.png  (16-bit PNG, scale=1000)

Camera names:
    - CAM_FRONT
    - CAM_FRONT_WIDE
    - CAM_FRONT_LEFT_WIDE
    - CAM_FRONT_RIGHT_WIDE
    - CAM_BACK_LEFT_WIDE
    - CAM_BACK_RIGHT_WIDE

Usage:
    ./generate.sh da3_t4 --num_gpus 8
    ./generate.sh da3_t4 --num_gpus 8 --max_samples 10
"""

import os
import os.path as osp
import sys
import signal
import pickle
import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Global flag for graceful shutdown
_shutdown_flag = False


def _signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global _shutdown_flag
    _shutdown_flag = True
    print("\n[!] Interrupt received, shutting down workers...")


def _worker_init():
    """Initialize worker to ignore SIGINT (parent handles it)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))

from base_generator import DepthGenerator, run_generator


# T4 paths
T4_ANN_FILE = '/mnt/nvme2/T4_processed/t4_infos_train.pkl'
T4_DATA_ROOT = '/mnt/nvme2/T4_datasets'
T4_OUTPUT_ROOT = '/mnt/nvme2/T4_datasets_da3_depth'

# Camera names (6 main cameras)
CAMERA_NAMES = [
    'CAM_FRONT',
    'CAM_FRONT_WIDE',
    'CAM_FRONT_LEFT_WIDE',
    'CAM_FRONT_RIGHT_WIDE',
    'CAM_BACK_LEFT_WIDE',
    'CAM_BACK_RIGHT_WIDE',
]


def load_annotations(ann_file: str) -> List[Dict]:
    """Load T4 annotation pickle file."""
    with open(ann_file, 'rb') as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        if 'data_list' in data:
            return data['data_list']
        if 'infos' in data:
            return data['infos']
    if isinstance(data, list):
        return data
    raise ValueError(f"Unknown annotation format in {ann_file}")


def extract_chunk_name(img_path: str) -> str:
    """Extract chunk name from T4 image path."""
    parts = img_path.replace("\\", "/").split("/")
    for i, part in enumerate(parts):
        if part == "t4_datasets" and i + 1 < len(parts):
            return parts[i + 1]
    return ""


class T4SampleDataset(Dataset):
    """Dataset for async sample loading (6 cameras per sample)."""

    def __init__(self, samples: List[Dict], data_root: str):
        self.samples = samples
        self.data_root = data_root

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        images_data = sample.get('images', {})

        # Load all 6 camera images and calibration
        images = []
        intrinsics_list = []
        extrinsics_list = []
        cam_names = []
        frame_id = None
        chunk_name = None

        for cam_name in CAMERA_NAMES:
            if cam_name not in images_data:
                continue

            cam_info = images_data[cam_name]
            img_path = cam_info.get('img_path', '')
            if not os.path.isabs(img_path):
                img_path = os.path.join(self.data_root, img_path)

            if not os.path.exists(img_path):
                continue

            # Load image
            image = cv2.imread(img_path)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            images.append(image)
            cam_names.append(cam_name)

            # Get frame_id and chunk_name from first camera
            if frame_id is None:
                frame_id = Path(img_path).stem
                chunk_name = extract_chunk_name(img_path)

            # Get intrinsic (3x3)
            cam2img = np.array(cam_info['cam2img'], dtype=np.float32)
            if cam2img.shape == (4, 4):
                cam2img = cam2img[:3, :3]
            intrinsics_list.append(cam2img)

            # Get extrinsic: ego2cam = inv(cam2ego)
            cam2ego = np.array(cam_info['cam2ego'], dtype=np.float32)
            ego2cam = np.linalg.inv(cam2ego)
            extrinsics_list.append(ego2cam)

        return {
            'images': images,
            'intrinsics': intrinsics_list,
            'extrinsics': extrinsics_list,
            'cam_names': cam_names,
            'frame_id': frame_id,
            'chunk_name': chunk_name,
        }


def collate_fn(batch):
    """Custom collate - just return the list of dicts."""
    return batch


class AsyncSaver:
    """Async PNG saver using thread pool."""

    def __init__(self, num_threads: int = 8):
        self.executor = ThreadPoolExecutor(max_workers=num_threads)
        self.futures = []

    def save(self, depth: np.ndarray, output_path: str, scale: int = 1000):
        """Submit async save task."""
        future = self.executor.submit(self._save_depth, depth, output_path, scale)
        self.futures.append(future)

        # Periodically clean completed futures
        if len(self.futures) > 200:
            self.futures = [f for f in self.futures if not f.done()]

    @staticmethod
    def _save_depth(depth: np.ndarray, output_path: str, scale: int):
        """Save depth as 16-bit PNG."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        depth_uint16 = np.clip(depth * scale, 0, 65535).astype(np.uint16)
        cv2.imwrite(output_path, depth_uint16, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    def wait_completion(self):
        """Wait for all pending saves."""
        for future in self.futures:
            future.result()
        self.futures = []

    def shutdown(self):
        self.wait_completion()
        self.executor.shutdown(wait=True)


class DA3T4Generator(DepthGenerator):
    """DA3 depth generator for T4 datasets with multi-view support."""

    DEFAULT_IMAGE_DIR = T4_DATA_ROOT
    DEFAULT_NUM_GPUS = 8

    def __init__(self):
        super().__init__(
            name='DA3-T4',
            output_dir=T4_OUTPUT_ROOT,
            description='Generate DA3 depth for T4 datasets (multi-view)'
        )
        self.samples = []

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add T4-specific arguments."""
        parser.add_argument('--ann_file', type=str, default=T4_ANN_FILE,
                           help='Path to annotation pickle file')
        parser.add_argument('--data_root', type=str, default=T4_DATA_ROOT,
                           help='Root directory for T4 images')
        parser.add_argument('--process_res', type=int, default=1600,
                           help='Processing resolution for DA3')
        parser.add_argument('--scale', type=int, default=1000,
                           help='Scale factor for 16-bit PNG (1000=mm precision)')
        parser.add_argument('--num_workers', type=int, default=4,
                           help='DataLoader workers per GPU')
        parser.add_argument('--save_threads', type=int, default=8,
                           help='Async save threads per GPU')
        parser.add_argument('--no_extrinsics', action='store_true',
                           help='Disable extrinsics for multi-view')
        parser.add_argument('--ref_view_strategy', type=str, default='saddle_balanced',
                           choices=['saddle_balanced', 'first', 'center', 'random'],
                           help='Reference view selection strategy for multi-view')
        parser.add_argument('--max_samples', type=int, default=None,
                           help='Maximum samples to process')

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load DA3 model with verbose suppression."""
        import warnings
        import logging
        import io
        import contextlib

        # Add DA3 source to path
        da3_src = '/mnt/nvme3/depth-anything-3/src'
        if da3_src not in sys.path:
            sys.path.insert(0, da3_src)

        # Suppress all warnings and verbose logging
        warnings.filterwarnings('ignore')
        logging.getLogger().setLevel(logging.ERROR)

        # Suppress DA3 verbose output during import
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from depth_anything_3.api import DepthAnything3

        device = torch.device(f'cuda:{gpu_id}')
        print(f"[GPU {gpu_id}] Loading DA3 model...")

        model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
        model = model.to(device=device)
        model.eval()

        print(f"[GPU {gpu_id}] Model loaded!")
        return model, device

    def process_image(self, model: Any, device: torch.device, image_path: str, **kwargs) -> Dict[str, Any]:
        """Not used - we process samples instead of single images."""
        raise NotImplementedError("DA3 T4 uses process_sample for multi-view processing")

    def save_results(self, results: Dict[str, Any], image_path: str, output_dir: str) -> None:
        """Not used - we save via AsyncSaver in worker."""
        raise NotImplementedError("DA3 T4 uses AsyncSaver for saving")

    def collect_samples(
        self,
        ann_file: str,
        output_root: str,
        data_root: str,
        skip_existing: bool = True,
    ) -> List[Dict]:
        """Collect samples to process, optionally skipping existing."""
        print(f"Loading annotations from {ann_file}...")
        all_samples = load_annotations(ann_file)
        print(f"Total samples: {len(all_samples)}")

        if not skip_existing:
            return all_samples

        remaining = []
        skipped = 0

        for sample in all_samples:
            images = sample.get('images', {})
            if not images:
                continue

            # Get frame ID and chunk name
            first_cam = next(iter(images.values()))
            img_path = first_cam.get('img_path', '')
            frame_id = Path(img_path).stem
            chunk_name = extract_chunk_name(img_path)

            # Check if all cameras are processed
            all_exist = True
            for cam_name in CAMERA_NAMES:
                if cam_name in images:
                    out_path = Path(output_root) / chunk_name / cam_name / f"{frame_id}.png"
                    if not out_path.exists():
                        all_exist = False
                        break

            if all_exist:
                skipped += 1
            else:
                remaining.append(sample)

        print(f"Skipped {skipped} existing, remaining: {len(remaining)}")
        return remaining

    def process_sample(
        self,
        model: Any,
        device: torch.device,
        sample_data: Dict,
        process_res: int,
        use_extrinsics: bool,
        ref_view_strategy: str = 'saddle_balanced',
    ) -> Dict[str, np.ndarray]:
        """Process one 6-camera sample with reference view selection."""
        import io
        import contextlib

        images = sample_data['images']
        intrinsics_list = sample_data['intrinsics']
        extrinsics_list = sample_data['extrinsics']
        cam_names = sample_data['cam_names']

        if len(images) < 6:
            return {}

        # Stack calibration
        intrinsics = np.stack(intrinsics_list, axis=0)
        extrinsics = np.stack(extrinsics_list, axis=0) if use_extrinsics else None

        # Run DA3 inference with reference view selection (suppress verbose output)
        with torch.no_grad():
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                prediction = model.inference(
                    images,
                    extrinsics=extrinsics,
                    intrinsics=intrinsics,
                    align_to_input_ext_scale=False,
                    process_res=process_res,
                    process_res_method='upper_bound_resize',
                    ref_view_strategy=ref_view_strategy,
                )

        # Collect depths
        depths = prediction.depth
        results = {}

        for cam_name, depth, image in zip(cam_names, depths, images):
            orig_h, orig_w = image.shape[:2]

            # Resize to original resolution
            depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
            depth_resized = torch.nn.functional.interpolate(
                depth_tensor, size=(orig_h, orig_w), mode='bilinear', align_corners=False
            ).squeeze().numpy()

            results[cam_name] = depth_resized

        return results

    def worker_process_samples(
        self,
        gpu_id: int,
        samples: List[Dict],
        data_root: str,
        output_root: str,
        progress_queue: mp.Queue,
        process_res: int = 1600,
        use_extrinsics: bool = True,
        ref_view_strategy: str = 'saddle_balanced',
        num_workers: int = 4,
        save_threads: int = 8,
        scale: int = 1000,
    ) -> None:
        """Worker process for single GPU - processes multi-view samples."""
        # Ignore SIGINT in worker - parent handles shutdown
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        try:
            torch.cuda.set_device(gpu_id)
            self.setup_gpu(gpu_id)

            # Load model
            model, device = self.load_model(gpu_id)

            # Create dataset and dataloader for async loading
            dataset = T4SampleDataset(samples, data_root)
            dataloader = DataLoader(
                dataset,
                batch_size=1,  # Process one 6-camera sample at a time
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collate_fn,
                prefetch_factor=2 if num_workers > 0 else None,
                persistent_workers=num_workers > 0
            )

            # Async saver
            saver = AsyncSaver(num_threads=save_threads)

            print(f"[GPU {gpu_id}] Processing {len(samples)} samples...")

            for batch in dataloader:
                sample_data = batch[0]  # batch_size=1

                if not sample_data['images']:
                    progress_queue.put(1)
                    continue

                try:
                    # Process multi-view with reference view selection
                    depths = self.process_sample(
                        model, device, sample_data,
                        process_res=process_res,
                        use_extrinsics=use_extrinsics,
                        ref_view_strategy=ref_view_strategy,
                    )

                    # Async save
                    frame_id = sample_data['frame_id']
                    chunk_name = sample_data['chunk_name']

                    for cam_name, depth in depths.items():
                        output_path = os.path.join(
                            output_root, chunk_name, cam_name, f"{frame_id}.png"
                        )
                        saver.save(depth, output_path, scale=scale)

                except Exception as e:
                    print(f"[GPU {gpu_id}] Error: {e}")

                progress_queue.put(1)

            # Wait for saves to complete
            saver.shutdown()
            print(f"[GPU {gpu_id}] Done!")

        except Exception as e:
            print(f"[GPU {gpu_id}] Fatal error: {e}")
            import traceback
            traceback.print_exc()

    def run(self, args: Optional[argparse.Namespace] = None) -> None:
        """Run the generator with multi-view sample processing."""
        if args is None:
            parser = self.create_parser()
            args = parser.parse_args()

        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Collect samples
        skip_existing = not args.no_skip_existing
        samples = self.collect_samples(
            args.ann_file,
            str(output_dir),
            args.data_root,
            skip_existing=skip_existing,
        )

        if not samples:
            print("All samples already processed!")
            return

        # Apply max_samples limit
        max_samples = getattr(args, 'max_samples', None)
        if max_samples:
            samples = samples[:max_samples]
            print(f"Limited to {max_samples} samples (--max_samples)")

        # Determine number of GPUs
        num_gpus = min(args.num_gpus, torch.cuda.device_count())
        if num_gpus == 0:
            raise RuntimeError("No CUDA GPUs available!")

        print(f"\n{'='*70}")
        print(f"{self.name} Generator (Multi-View)")
        print(f"{'='*70}")
        print(f"Annotation: {args.ann_file}")
        print(f"Data root: {args.data_root}")
        print(f"Output: {output_dir}")
        print(f"GPUs: {num_gpus}")
        print(f"Samples to process: {len(samples)}")
        print(f"Process resolution: {args.process_res}")
        print(f"Ref view strategy: {args.ref_view_strategy}")
        print(f"Scale factor: {args.scale}")
        print(f"Workers per GPU: {args.num_workers}")
        print(f"Save threads per GPU: {args.save_threads}")
        print(f"{'='*70}\n")

        # Split across GPUs
        samples_per_gpu = len(samples) // num_gpus
        gpu_assignments = []

        for gpu_id in range(num_gpus):
            start = gpu_id * samples_per_gpu
            end = len(samples) if gpu_id == num_gpus - 1 else start + samples_per_gpu
            gpu_assignments.append(samples[start:end])
            print(f"GPU {gpu_id}: {len(gpu_assignments[-1])} samples")

        # Install signal handler for graceful shutdown
        global _shutdown_flag
        _shutdown_flag = False
        original_handler = signal.signal(signal.SIGINT, _signal_handler)

        # Start workers
        progress_queue = mp.Queue()
        processes = []

        try:
            for gpu_id in range(num_gpus):
                p = mp.Process(
                    target=self.worker_process_samples,
                    args=(
                        gpu_id,
                        gpu_assignments[gpu_id],
                        args.data_root,
                        str(output_dir),
                        progress_queue,
                    ),
                    kwargs={
                        'process_res': args.process_res,
                        'use_extrinsics': not args.no_extrinsics,
                        'ref_view_strategy': args.ref_view_strategy,
                        'num_workers': args.num_workers,
                        'save_threads': args.save_threads,
                        'scale': args.scale,
                    }
                )
                p.start()
                processes.append(p)

            # Monitor progress
            pbar = tqdm(total=len(samples), desc="Processing")
            processed = 0

            while processed < len(samples) and not _shutdown_flag:
                try:
                    count = progress_queue.get(timeout=1)
                    processed += count
                    pbar.update(count)
                except:
                    if all(not p.is_alive() for p in processes):
                        break

            pbar.close()

        finally:
            # Restore original signal handler
            signal.signal(signal.SIGINT, original_handler)

            # Terminate all workers on shutdown
            if _shutdown_flag:
                print("[!] Terminating workers...")
                for p in processes:
                    if p.is_alive():
                        p.terminate()
                for p in processes:
                    p.join(timeout=5)
                    if p.is_alive():
                        p.kill()
                print("[!] All workers terminated")
            else:
                # Normal shutdown - wait for completion
                for p in processes:
                    p.join()

        print(f"\nDone! Processed {processed} samples")
        print(f"Output saved to: {output_dir}")


if __name__ == '__main__':
    run_generator(DA3T4Generator)
