#!/usr/bin/env python
"""
Prior-Depth-Anything depth generator for T4 datasets.

Uses sparse LiDAR depth as prior to generate dense metric depth.
Processes each camera independently (unlike DA3 which processes 6 cameras together).

Optimizations:
1. Multi-GPU parallel processing with mp.Process
2. DataLoader with prefetching for async I/O
3. ThreadPoolExecutor for async PNG saving
4. Skip existing files support
5. Pinned memory for faster CPU->GPU transfers
6. Pre-allocated GPU tensors with non_blocking transfers
7. cudnn.benchmark for optimized convolution kernels
8. channels_last memory format for better GPU memory access
9. torch.inference_mode() for faster inference
10. CUDA streams with double-buffering for overlapped data transfer

Output structure: {output_root}/{chunk_name}/{cam_name}/{frame_id}.png
  - 16-bit PNG with scale factor 650 (1 unit = 1.54mm, max 100m)

Usage:
    python priorda_t4.py --num_gpus 8

Camera mapping (6 main cameras):
    - CAM_FRONT
    - CAM_FRONT_WIDE
    - CAM_FRONT_LEFT_WIDE
    - CAM_FRONT_RIGHT_WIDE
    - CAM_BACK_LEFT_WIDE
    - CAM_BACK_RIGHT_WIDE
"""

import os
import sys
import pickle
import argparse
import signal
import atexit
from typing import Dict, List, Optional, Tuple

# Enable persistent torch.compile cache across processes/runs
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/torch_inductor_cache')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import gc
import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# Global process tracker for cleanup
_active_processes: List[mp.Process] = []
_cleanup_done = False


def cleanup_processes():
    """Terminate all child processes on exit."""
    global _cleanup_done
    if _cleanup_done:
        return
    _cleanup_done = True

    if _active_processes:
        print("\nCleaning up child processes...")
        for p in _active_processes:
            if p.is_alive():
                p.terminate()
        # Give them time to terminate gracefully
        for p in _active_processes:
            p.join(timeout=2)
        # Force kill any remaining
        for p in _active_processes:
            if p.is_alive():
                p.kill()
        print("Cleanup complete.")


def signal_handler(signum, frame):
    """Handle interrupt signals."""
    print(f"\nReceived signal {signum}, shutting down...")
    cleanup_processes()
    sys.exit(1)


# Register cleanup handlers
atexit.register(cleanup_processes)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# Camera names to use (6 main cameras)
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


def load_sparse_lidar_depth(lidar_depth_dir: str, chunk_name: str, cam_name: str, frame_id: str) -> Optional[np.ndarray]:
    """Load pre-computed sparse LiDAR depth.

    Returns:
        sparse_depth_map: [H, W] sparse depth map with zeros for invalid pixels
    """
    depth_path = Path(lidar_depth_dir) / chunk_name / cam_name / f"{frame_id}.npz"
    if not depth_path.exists():
        return None

    data = np.load(depth_path)
    indices = data['indices'].astype(np.int32)  # [N, 2] (row, col)
    values = data['values'].astype(np.float32)  # [N]
    shape = data['shape'].astype(np.int32)  # [H, W]

    H, W = shape
    sparse_depth_map = np.zeros((H, W), dtype=np.float32)
    sparse_depth_map[indices[:, 0], indices[:, 1]] = values

    return sparse_depth_map


class T4CameraDataset(Dataset):
    """Dataset for camera-level async loading."""

    def __init__(
        self,
        samples: List[Dict],
        data_root: str,
        lidar_depth_dir: str,
    ):
        """Build flat list of (sample, camera) pairs."""
        self.data_root = data_root
        self.lidar_depth_dir = lidar_depth_dir
        self.items = []

        for sample in samples:
            images_data = sample.get('images', {})
            if not images_data:
                continue

            # Get chunk name and frame ID
            chunk_name = None
            frame_id = None
            for cam_name in CAMERA_NAMES:
                if cam_name in images_data:
                    img_path = images_data[cam_name].get('img_path', '')
                    frame_id = Path(img_path).stem
                    chunk_name = extract_chunk_name(img_path)
                    break

            if not chunk_name or not frame_id:
                continue

            # Add each camera as separate item
            for cam_name in CAMERA_NAMES:
                if cam_name not in images_data:
                    continue

                cam_info = images_data[cam_name]
                img_path = cam_info.get('img_path', '')
                if not os.path.isabs(img_path):
                    img_path = os.path.join(data_root, img_path)

                self.items.append({
                    'img_path': img_path,
                    'cam_name': cam_name,
                    'frame_id': frame_id,
                    'chunk_name': chunk_name,
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        img_path = item['img_path']
        cam_name = item['cam_name']
        frame_id = item['frame_id']
        chunk_name = item['chunk_name']

        # Load image
        image = cv2.imread(img_path)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load sparse LiDAR depth
        sparse_depth = load_sparse_lidar_depth(
            self.lidar_depth_dir, chunk_name, cam_name, frame_id
        )

        return {
            'image': image,
            'sparse_depth': sparse_depth,
            'img_path': img_path,
            'cam_name': cam_name,
            'frame_id': frame_id,
            'chunk_name': chunk_name,
        }


def collate_fn(batch):
    """Custom collate - filter out invalid items."""
    valid = [b for b in batch if b['image'] is not None and b['sparse_depth'] is not None]
    return valid


class AsyncSaver:
    """Async PNG saver using thread pool."""

    def __init__(self, num_threads: int = 8):
        self.executor = ThreadPoolExecutor(max_workers=num_threads)
        self.futures = []

    def save(self, depth: np.ndarray, output_path: str, scale: int = 650):
        """Submit async save task."""
        # CRITICAL: Make a copy of the depth array to avoid holding references
        # to large numpy arrays from the main processing loop
        depth_copy = depth.copy()
        future = self.executor.submit(self._save_depth, depth_copy, output_path, scale)
        self.futures.append(future)

        # More aggressive cleanup - don't let futures pile up
        if len(self.futures) > 50:
            self.futures = [f for f in self.futures if not f.done()]

    @staticmethod
    def _save_depth(depth: np.ndarray, output_path: str, scale: int):
        """Save depth as 16-bit PNG."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        depth_uint16 = np.clip(depth * scale, 0, 65535).astype(np.uint16)
        cv2.imwrite(output_path, depth_uint16, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    def wait_completion(self):
        """Wait for all pending saves."""
        for future in self.futures:
            future.result()
        self.futures = []

    def shutdown(self):
        self.wait_completion()
        self.executor.shutdown(wait=True)


def load_priorda_model(gpu_id: int, version: str = '1.1', coarse_only: bool = False):
    """Load Prior-Depth-Anything model on specific GPU."""
    # Add Prior-Depth-Anything to path
    priorda_path = '/mnt/nvme0/Prior-Depth-Anything'
    if priorda_path not in sys.path:
        sys.path.insert(0, priorda_path)

    from prior_depth_anything import PriorDepthAnything

    device = f'cuda:{gpu_id}'
    print(f"[GPU {gpu_id}] Loading Prior-Depth-Anything model (version={version}, coarse_only={coarse_only})...")

    model = PriorDepthAnything(
        device=device,
        version=version,
        coarse_only=coarse_only,
    )

    # Ensure model is in eval mode (disables dropout, batchnorm training behavior)
    model.model.eval()

    # NOTE: torch.compile() disabled - model uses custom autograd.Function with
    # .stride() calls that are incompatible with dynamo tracing.
    # Other optimizations (cudnn.benchmark, channels_last, inference_mode,
    # CUDA streams, xFormers) still provide significant speedups.

    print(f"[GPU {gpu_id}] Model loaded!")
    return model, device


def process_camera(
    model,
    image_path: str,
    sparse_depth: np.ndarray,
) -> Optional[np.ndarray]:
    """Process a single camera image with sparse LiDAR prior.

    Args:
        model: PriorDepthAnything model
        image_path: Path to RGB image
        sparse_depth: [H, W] sparse depth map

    Returns:
        Dense depth map [H, W] or None if failed
    """
    try:
        pred_depth = model.infer_one_sample(
            image=image_path,
            prior=sparse_depth,
            pattern=None,  # Use sparse depth directly
            visualize=False
        )
        return pred_depth.detach().cpu().numpy()
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def preprocess_batch(
    images: List[np.ndarray],
    sparse_depths: List[np.ndarray],
    device: str,
) -> Dict[str, torch.Tensor]:
    """Preprocess a batch of images and sparse depths for model.forward().

    Optimized version that pre-allocates GPU tensors and uses non_blocking
    transfers to overlap CPU->GPU data movement with computation.

    Args:
        images: List of RGB images [H, W, 3] uint8
        sparse_depths: List of sparse depth maps [H, W] float32
        device: Target device

    Returns:
        Dict with batched tensors ready for model.forward()
    """
    min_depth = 0.0001
    B = len(images)
    H, W = images[0].shape[:2]

    # Pre-allocate GPU tensors with channels_last format for better GPU performance
    batch_rgb = torch.empty((B, 3, H, W), dtype=torch.uint8, device=device,
                            memory_format=torch.channels_last)
    batch_sparse = torch.empty((B, 1, H, W), dtype=torch.float32, device=device,
                               memory_format=torch.channels_last)

    for i, (img, sparse) in enumerate(zip(images, sparse_depths)):
        # Transfer with non_blocking (benefits from pin_memory in DataLoader)
        # Image: [H, W, 3] -> [3, H, W]
        batch_rgb[i] = torch.from_numpy(img).permute(2, 0, 1).to(device, non_blocking=True)
        # Sparse depth: [H, W] -> [1, H, W]
        batch_sparse[i, 0] = torch.from_numpy(sparse).to(device, non_blocking=True)

    # Compute masks on GPU (avoids CPU->GPU transfer for these)
    batch_mask = (batch_sparse > min_depth)
    batch_cover = torch.zeros_like(batch_mask)

    return {
        'rgb': batch_rgb,
        'sparse_depth': batch_sparse,
        'sparse_mask': batch_mask,
        'cover_mask': batch_cover,
    }


@torch.inference_mode()  # Faster than @torch.no_grad()
def process_batch(
    model,
    batch_data: List[Dict],
) -> List[Dict]:
    """Process a batch of camera images with sparse LiDAR priors using true batching.

    Args:
        model: PriorDepthAnything model
        batch_data: List of dicts with 'image', 'sparse_depth', 'cam_name', 'frame_id', 'chunk_name'

    Returns:
        List of dicts with 'depth', 'cam_name', 'frame_id', 'chunk_name'
    """
    if not batch_data:
        return []

    device = model.device
    results = []

    # Prepare batched inputs
    images = [item['image'] for item in batch_data]
    sparse_depths = [item['sparse_depth'] for item in batch_data]

    try:
        # Preprocess batch
        batch = preprocess_batch(images, sparse_depths, device)

        # Call model.forward() directly for batched inference
        pred_depths = model.forward(
            images=batch['rgb'],
            sparse_depths=batch['sparse_depth'],
            sparse_masks=batch['sparse_mask'],
            cover_masks=batch['cover_mask'],
            prior_depths=batch['sparse_depth'],  # Use sparse as prior
            pattern=None,
        )  # [B, 1, H, W]

        # Convert to numpy and build results
        pred_depths = pred_depths.detach().cpu().numpy()
        for i, item in enumerate(batch_data):
            results.append({
                'depth': pred_depths[i, 0],  # [H, W]
                'cam_name': item['cam_name'],
                'frame_id': item['frame_id'],
                'chunk_name': item['chunk_name'],
            })

    except Exception as e:
        print(f"Batch processing error: {e}")
        import traceback
        traceback.print_exc()

    return results


def worker_process(
    gpu_id: int,
    samples: List[Dict],
    data_root: str,
    lidar_depth_dir: str,
    output_root: str,
    progress_queue: mp.Queue,
    version: str = '1.1',
    coarse_only: bool = False,
    batch_size: int = 6,
    num_workers: int = 4,
    save_threads: int = 8,
    scale: int = 650,
):
    """Worker process for single GPU with batched inference and async I/O."""
    try:
        torch.cuda.set_device(gpu_id)

        # Enable cudnn optimizations for consistent input sizes
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

        # Load model
        model, device = load_priorda_model(gpu_id, version=version, coarse_only=coarse_only)

        # Create dataset and dataloader for async loading
        # CRITICAL: Limit workers and prefetch to prevent memory explosion
        # With 8 GPUs, each GPU should use at most 4 workers to keep total < 32
        # pin_memory=False to avoid locking physical memory that can't be swapped
        safe_num_workers = min(num_workers, 4)  # Cap at 4 workers per GPU
        safe_prefetch = 2 if safe_num_workers > 0 else None  # Minimal prefetch

        dataset = T4CameraDataset(samples, data_root, lidar_depth_dir)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,  # Batch multiple cameras together
            shuffle=False,
            num_workers=safe_num_workers,
            collate_fn=collate_fn,
            prefetch_factor=safe_prefetch,  # Reduced prefetch to prevent memory buildup
            persistent_workers=False,  # Allow workers to be recycled to free memory
            pin_memory=False,  # CRITICAL: Disable to prevent physical memory exhaustion
        )

        print(f"[GPU {gpu_id}] DataLoader: workers={safe_num_workers}, prefetch={safe_prefetch}, pin_memory=False")

        # Async saver
        saver = AsyncSaver(num_threads=save_threads)

        # Create CUDA stream for async data transfer (double-buffering)
        transfer_stream = torch.cuda.Stream(device=device)

        n_cameras = len(dataset)
        print(f"[GPU {gpu_id}] Processing {len(samples)} samples ({n_cameras} camera frames) with batch_size={batch_size}...")

        def filter_valid_batch(batch):
            """Filter items with enough LiDAR points."""
            if not batch:
                return []
            valid = []
            for item in batch:
                n_points = (item['sparse_depth'] > 0).sum()
                if n_points >= 100:
                    valid.append(item)
            return valid

        def preprocess_batch_async(batch_data, stream):
            """Preprocess batch on specified CUDA stream."""
            if not batch_data:
                return None
            with torch.cuda.stream(stream):
                images = [item['image'] for item in batch_data]
                sparse_depths = [item['sparse_depth'] for item in batch_data]
                return preprocess_batch(images, sparse_depths, device)

        def cleanup_batch(batch_dict):
            """Explicitly delete GPU tensors to free memory."""
            if batch_dict is None:
                return
            for key in list(batch_dict.keys()):
                if isinstance(batch_dict[key], torch.Tensor):
                    del batch_dict[key]
            batch_dict.clear()

        processed_count = 0
        dataloader_iter = iter(dataloader)

        # Prefetch first batch
        try:
            next_raw_batch = next(dataloader_iter)
        except StopIteration:
            next_raw_batch = None

        next_valid_batch = filter_valid_batch(next_raw_batch)

        # Start async transfer of first batch
        next_preprocessed = preprocess_batch_async(next_valid_batch, transfer_stream)
        next_batch_metadata = next_valid_batch  # Keep metadata for later

        batch_count = 0  # Track batches for periodic cleanup
        CLEANUP_INTERVAL = 50  # Clean memory every N batches

        while next_batch_metadata is not None:
            # Current batch (already being transferred)
            current_preprocessed = next_preprocessed
            current_batch_metadata = next_batch_metadata

            # Prefetch next raw batch from CPU (while GPU may still be transferring)
            try:
                next_raw_batch = next(dataloader_iter)
            except StopIteration:
                next_raw_batch = None

            next_valid_batch = filter_valid_batch(next_raw_batch)
            next_raw_batch = None  # Release reference, GC will handle the rest

            # Wait for current batch transfer to complete
            transfer_stream.synchronize()

            # Start async transfer of next batch (overlaps with GPU compute below)
            next_preprocessed = preprocess_batch_async(next_valid_batch, transfer_stream)
            next_batch_metadata = next_valid_batch

            # Process current batch on default stream (while next batch transfers)
            if current_preprocessed is not None:
                try:
                    # Call model.forward() directly with preprocessed tensors
                    pred_depths = model.forward(
                        images=current_preprocessed['rgb'],
                        sparse_depths=current_preprocessed['sparse_depth'],
                        sparse_masks=current_preprocessed['sparse_mask'],
                        cover_masks=current_preprocessed['cover_mask'],
                        prior_depths=current_preprocessed['sparse_depth'],
                        pattern=None,
                    )

                    # CRITICAL: Convert to numpy and IMMEDIATELY delete GPU tensor
                    pred_depths_np = pred_depths.detach().cpu().numpy()
                    del pred_depths  # Explicitly release GPU memory

                    for i, item in enumerate(current_batch_metadata):
                        output_path = os.path.join(
                            output_root, item['chunk_name'], item['cam_name'], f"{item['frame_id']}.png"
                        )
                        saver.save(pred_depths_np[i, 0], output_path, scale=scale)

                    del pred_depths_np  # Release numpy array after use
                    processed_count += len(current_batch_metadata)

                    # Report progress (roughly per sample = 6 cameras)
                    if processed_count >= 6:
                        progress_queue.put(processed_count // 6)
                        processed_count = processed_count % 6

                except Exception as e:
                    print(f"[GPU {gpu_id}] Batch error: {e}")
                    import traceback
                    traceback.print_exc()

            # CRITICAL: Clean up current batch tensors after processing
            cleanup_batch(current_preprocessed)
            current_preprocessed = None
            current_batch_metadata = None  # Just release reference, don't clear items

            batch_count += 1

            # Periodic deep cleanup to prevent memory fragmentation
            if batch_count % CLEANUP_INTERVAL == 0:
                gc.collect()
                torch.cuda.empty_cache()

        # Report remaining progress
        if processed_count > 0:
            progress_queue.put(1)

        # Clean up remaining references
        cleanup_batch(next_preprocessed)
        next_preprocessed = None
        next_batch_metadata = None
        del dataloader_iter

        # Wait for saves to complete
        saver.shutdown()

        # Final memory cleanup
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        print(f"[GPU {gpu_id}] Done! (processed {batch_count} batches)")

    except Exception as e:
        print(f"[GPU {gpu_id}] Fatal error: {e}")
        import traceback
        traceback.print_exc()


def collect_samples(
    ann_file: str,
    output_root: str,
    lidar_depth_dir: str,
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
        any_lidar = False  # At least one camera has LiDAR depth

        for cam_name in CAMERA_NAMES:
            if cam_name in images:
                # Check if LiDAR depth exists
                lidar_path = Path(lidar_depth_dir) / chunk_name / cam_name / f"{frame_id}.npz"
                if lidar_path.exists():
                    any_lidar = True
                    # Check if output exists
                    out_path = Path(output_root) / chunk_name / cam_name / f"{frame_id}.png"
                    if not out_path.exists():
                        all_exist = False
                        break

        if not any_lidar:
            skipped += 1
            continue

        if all_exist:
            skipped += 1
        else:
            remaining.append(sample)

    print(f"Skipped {skipped} (existing or no LiDAR), remaining: {len(remaining)}")
    return remaining


def main():
    parser = argparse.ArgumentParser(description='Prior-Depth-Anything Generator for T4')
    parser.add_argument('--ann_file', type=str,
                        default='/mnt/nvme2/T4_processed/t4_infos_val.pkl')
    parser.add_argument('--data_root', type=str,
                        default='/mnt/nvme2/T4_datasets')
    parser.add_argument('--lidar_depth_dir', type=str,
                        default='/mnt/nvme3/T4_datasets_lidar_depth')
    parser.add_argument('--output_root', type=str,
                        default='/mnt/nvme1/data/T4_datasets_priorda_depth')
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--version', type=str, default='1.1',
                        choices=['1.0', '1.1'], help='Model version')
    parser.add_argument('--coarse_only', action='store_true',
                        help='Only run coarse stage (faster but less accurate)')
    parser.add_argument('--batch_size', type=int, default=6,
                        help='Batch size per GPU (6 = one full sample)')
    parser.add_argument('--scale', type=int, default=650,
                        help='Scale factor for 16-bit PNG (650=1.54mm precision, max 100m)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers per GPU (capped at 4 to prevent memory issues)')
    parser.add_argument('--save_threads', type=int, default=8,
                        help='Async save threads per GPU')
    parser.add_argument('--no_skip_existing', action='store_true')
    parser.add_argument('--max_samples', type=int, default=None)
    args = parser.parse_args()

    mp.set_start_method('spawn', force=True)

    print("=" * 70)
    print("Prior-Depth-Anything Generator for T4")
    print("=" * 70)
    print(f"Annotation: {args.ann_file}")
    print(f"Data root: {args.data_root}")
    print(f"LiDAR depth: {args.lidar_depth_dir}")
    print(f"Output: {args.output_root}")
    print(f"GPUs: {args.num_gpus}")
    print(f"Model version: {args.version}")
    print(f"Coarse only: {args.coarse_only}")
    print(f"Batch size: {args.batch_size}")
    print(f"Scale: {args.scale}")
    print(f"Workers per GPU: {args.num_workers}")
    print(f"Save threads per GPU: {args.save_threads}")
    print("=" * 70)

    # Collect samples
    skip_existing = not args.no_skip_existing
    samples = collect_samples(
        args.ann_file,
        args.output_root,
        args.lidar_depth_dir,
        skip_existing=skip_existing,
    )

    if not samples:
        print("All samples already processed!")
        return

    if args.max_samples:
        samples = samples[:args.max_samples]
        print(f"Limited to {args.max_samples} samples")

    # Create output directory
    os.makedirs(args.output_root, exist_ok=True)

    # Split across GPUs
    num_gpus = min(args.num_gpus, torch.cuda.device_count())
    samples_per_gpu = len(samples) // num_gpus
    gpu_assignments = []

    for gpu_id in range(num_gpus):
        start = gpu_id * samples_per_gpu
        end = len(samples) if gpu_id == num_gpus - 1 else start + samples_per_gpu
        gpu_assignments.append(samples[start:end])
        print(f"GPU {gpu_id}: {len(gpu_assignments[-1])} samples")

    # Start workers (use global list for cleanup handler)
    global _active_processes
    progress_queue = mp.Queue()
    _active_processes = []

    for gpu_id in range(num_gpus):
        p = mp.Process(
            target=worker_process,
            args=(
                gpu_id,
                gpu_assignments[gpu_id],
                args.data_root,
                args.lidar_depth_dir,
                args.output_root,
                progress_queue,
            ),
            kwargs={
                'version': args.version,
                'coarse_only': args.coarse_only,
                'batch_size': args.batch_size,
                'num_workers': args.num_workers,
                'save_threads': args.save_threads,
                'scale': args.scale,
            }
        )
        p.start()
        _active_processes.append(p)

    # Monitor progress
    pbar = tqdm(total=len(samples), desc="Processing samples")
    processed = 0

    while processed < len(samples):
        try:
            count = progress_queue.get(timeout=1)
            processed += count
            pbar.update(count)
        except:
            if all(not p.is_alive() for p in _active_processes):
                break

    pbar.close()

    # Wait for all processes
    for p in _active_processes:
        p.join()

    # Clear the list after successful completion
    _active_processes = []

    print(f"\nDone! Processed {processed} samples")
    print(f"Output saved to: {args.output_root}")


if __name__ == '__main__':
    main()
