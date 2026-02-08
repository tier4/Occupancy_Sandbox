#!/usr/bin/env python
"""
Base class for multi-GPU feature/depth/segmentation generators.

This module provides a unified framework for generating various types of
ground truth data for nuScenes dataset with:
- Multi-GPU parallel processing (8 GPUs by default)
- Skip existing files support
- Progress tracking
- Consistent CLI arguments

Usage:
    Subclass BaseGenerator and implement:
    - load_model(gpu_id) -> model, device
    - process_image(model, device, image_path, **kwargs) -> result_dict
    - get_output_files(image_path) -> list of output file stems

Example:
    class MyGenerator(BaseGenerator):
        def __init__(self):
            super().__init__(
                name='my_generator',
                output_dir='data/nuscenes_my_feature',
                description='Generate my features'
            )

        def load_model(self, gpu_id):
            model = ...
            device = torch.device(f'cuda:{gpu_id}')
            return model, device

        def process_image(self, model, device, image_path, **kwargs):
            features = ...
            return {'features': features}

        def save_results(self, results, image_path, output_dir):
            stem = Path(image_path).stem
            np.save(f'{output_dir}/{stem}.npy', results['features'])
"""

import os
import os.path as osp
import argparse
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import tqdm


class BaseGenerator(ABC):
    """Base class for multi-GPU feature generators."""

    # Default nuScenes paths
    DEFAULT_IMAGE_DIR = '/mnt/nvme0/data/nuscenes/samples/'
    DEFAULT_OUTPUT_BASE = '/mnt/nvme0/data'
    DEFAULT_NUM_GPUS = 8

    def __init__(
        self,
        name: str,
        output_dir: str,
        description: str = '',
        batch_size: int = 1,
        num_workers: int = 2,
    ):
        """
        Initialize the generator.

        Args:
            name: Generator name (used in logging)
            output_dir: Default output directory
            description: Description for CLI help
            batch_size: Default batch size per GPU
            num_workers: Default DataLoader workers per GPU
        """
        self.name = name
        self.default_output_dir = output_dir
        self.description = description
        self.default_batch_size = batch_size
        self.default_num_workers = num_workers

    @abstractmethod
    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """
        Load model on specific GPU.

        Args:
            gpu_id: GPU device ID

        Returns:
            Tuple of (model, device)
        """
        pass

    @abstractmethod
    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process a single image.

        Args:
            model: Loaded model
            device: CUDA device
            image_path: Path to input image
            **kwargs: Additional arguments (e.g., metadata)

        Returns:
            Dictionary of results to be saved
        """
        pass

    @abstractmethod
    def save_results(
        self,
        results: Dict[str, Any],
        image_path: str,
        output_dir: str
    ) -> None:
        """
        Save processing results to disk.

        Args:
            results: Dictionary returned by process_image
            image_path: Original image path
            output_dir: Output directory
        """
        pass

    def get_output_files(self, image_path: str) -> List[str]:
        """
        Get list of output file stems for an image.
        Override this if your generator produces multiple files per image.

        Args:
            image_path: Input image path

        Returns:
            List of output file stems (without extension)
        """
        return [Path(image_path).stem]

    def setup_gpu(self, gpu_id: int) -> None:
        """
        Setup GPU-specific optimizations.

        Args:
            gpu_id: GPU device ID
        """
        torch.cuda.set_device(gpu_id)

        # Enable TF32 for Ampere+ GPUs (PyTorch 2.x API)
        if torch.cuda.get_device_properties(gpu_id).major >= 8:
            # New API for PyTorch 2.x
            if hasattr(torch.backends.cuda.matmul, 'fp32_precision'):
                torch.backends.cuda.matmul.fp32_precision = 'tf32'
                torch.backends.cudnn.conv.fp32_precision = 'tf32'
            else:
                # Fallback for older PyTorch
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

    def collect_image_paths(
        self,
        image_dir: str,
        output_dir: str,
        skip_existing: bool = True,
        camera_filter: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Collect all image paths from nuScenes samples directory.

        Args:
            image_dir: Directory containing camera subdirectories
            output_dir: Output directory (for skip existing check)
            skip_existing: Whether to skip already processed images
            camera_filter: List of camera names to process (None = all)

        Returns:
            List of image paths to process
        """
        all_paths = []

        for view_dir in sorted(os.listdir(image_dir)):
            view_path = osp.join(image_dir, view_dir)
            if not osp.isdir(view_path):
                continue

            # Filter cameras if specified
            if camera_filter and view_dir not in camera_filter:
                continue

            for image_name in os.listdir(view_path):
                if image_name.endswith(('.jpg', '.png')):
                    all_paths.append(osp.join(view_path, image_name))

        total_images = len(all_paths)
        print(f"Found {total_images} images")

        # Filter out already processed
        if skip_existing:
            existing_files = set(f.stem for f in Path(output_dir).glob('*.npy'))
            remaining = []

            for path in all_paths:
                output_stems = self.get_output_files(path)
                # Only include if ANY output file is missing
                if not all(stem in existing_files for stem in output_stems):
                    remaining.append(path)

            skipped = total_images - len(remaining)
            if skipped > 0:
                print(f"Skipping {skipped} already processed images")
            print(f"Remaining: {len(remaining)} images")

            return remaining

        return all_paths

    def split_across_gpus(
        self,
        items: List[Any],
        num_gpus: int
    ) -> List[List[Any]]:
        """
        Split items evenly across GPUs.

        Args:
            items: List of items to distribute
            num_gpus: Number of GPUs

        Returns:
            List of lists, one per GPU
        """
        items_per_gpu = len(items) // num_gpus
        gpu_assignments = []

        for gpu_id in range(num_gpus):
            start_idx = gpu_id * items_per_gpu
            if gpu_id == num_gpus - 1:
                end_idx = len(items)
            else:
                end_idx = start_idx + items_per_gpu
            gpu_assignments.append(items[start_idx:end_idx])

        return gpu_assignments

    def worker_process(
        self,
        gpu_id: int,
        image_paths: List[str],
        output_dir: str,
        progress_queue: mp.Queue,
        **kwargs
    ) -> None:
        """
        Worker process for a single GPU.

        Args:
            gpu_id: GPU device ID
            image_paths: List of images to process
            output_dir: Output directory
            progress_queue: Queue for progress updates
            **kwargs: Additional arguments passed to process_image
        """
        try:
            self.setup_gpu(gpu_id)

            print(f"[GPU {gpu_id}] Loading model...")
            model, device = self.load_model(gpu_id)
            print(f"[GPU {gpu_id}] Model loaded, processing {len(image_paths)} images")

            for image_path in image_paths:
                try:
                    results = self.process_image(model, device, image_path, **kwargs)
                    self.save_results(results, image_path, output_dir)
                    progress_queue.put(1)
                except Exception as e:
                    print(f"[GPU {gpu_id}] Error processing {image_path}: {e}")
                    import traceback
                    traceback.print_exc()
                    progress_queue.put(1)  # Still count as processed for progress

        except Exception as e:
            print(f"[GPU {gpu_id}] Fatal error: {e}")
            import traceback
            traceback.print_exc()

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """
        Add generator-specific arguments to parser.
        Override to add custom arguments.

        Args:
            parser: Argument parser
        """
        pass

    def create_parser(self) -> argparse.ArgumentParser:
        """
        Create argument parser with common arguments.

        Returns:
            Configured argument parser
        """
        parser = argparse.ArgumentParser(
            description=self.description or f'{self.name} generator'
        )

        # Common arguments
        parser.add_argument(
            '--num_gpus', type=int, default=self.DEFAULT_NUM_GPUS,
            help='Number of GPUs to use'
        )
        parser.add_argument(
            '--max_images', type=int, default=None,
            help='Maximum images to process (for testing)'
        )
        parser.add_argument(
            '--output_dir', type=str, default=self.default_output_dir,
            help='Output directory'
        )
        parser.add_argument(
            '--image_dir', type=str, default=self.DEFAULT_IMAGE_DIR,
            help='Input image directory'
        )
        parser.add_argument(
            '--no_skip_existing', action='store_true',
            help='Process all images, even if output exists'
        )
        parser.add_argument(
            '--batch_size', type=int, default=self.default_batch_size,
            help='Batch size per GPU'
        )

        # Add generator-specific arguments
        self.add_arguments(parser)

        return parser

    def run(self, args: Optional[argparse.Namespace] = None) -> None:
        """
        Run the generator.

        Args:
            args: Parsed arguments (if None, will parse from command line)
        """
        if args is None:
            parser = self.create_parser()
            args = parser.parse_args()

        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Collect image paths
        skip_existing = not args.no_skip_existing
        image_paths = self.collect_image_paths(
            args.image_dir,
            str(output_dir),
            skip_existing=skip_existing
        )

        if len(image_paths) == 0:
            print("All images already processed!")
            return

        # Apply max_images limit
        if args.max_images is not None:
            image_paths = image_paths[:args.max_images]
            print(f"Limited to {args.max_images} images (--max_images)")

        # Determine number of GPUs
        num_gpus = min(args.num_gpus, torch.cuda.device_count())
        if num_gpus == 0:
            raise RuntimeError("No CUDA GPUs available!")

        print(f"\n{'='*70}")
        print(f"{self.name} Generator")
        print(f"{'='*70}")
        print(f"GPUs: {num_gpus}")
        print(f"Images to process: {len(image_paths)}")
        print(f"Output directory: {output_dir}")
        print(f"{'='*70}\n")

        # Split across GPUs
        gpu_assignments = self.split_across_gpus(image_paths, num_gpus)
        for i, paths in enumerate(gpu_assignments):
            print(f"GPU {i}: {len(paths)} images")

        # Prepare extra kwargs for worker
        extra_kwargs = self.get_worker_kwargs(args)

        # Create progress queue and start workers
        progress_queue = mp.Queue()
        processes = []

        for gpu_id in range(num_gpus):
            p = mp.Process(
                target=self.worker_process,
                args=(
                    gpu_id,
                    gpu_assignments[gpu_id],
                    str(output_dir),
                    progress_queue
                ),
                kwargs=extra_kwargs
            )
            p.start()
            processes.append(p)

        # Monitor progress
        pbar = tqdm(total=len(image_paths), desc="Processing")
        processed = 0

        while processed < len(image_paths):
            try:
                count = progress_queue.get(timeout=1)
                processed += count
                pbar.update(count)
            except:
                if all(not p.is_alive() for p in processes):
                    break

        pbar.close()

        # Wait for all processes
        for p in processes:
            p.join()

        print(f"\nDone! Processed {processed} images")
        print(f"Output saved to: {output_dir}")

    def get_worker_kwargs(self, args: argparse.Namespace) -> Dict[str, Any]:
        """
        Get extra keyword arguments to pass to worker process.
        Override to pass additional data to process_image.

        Args:
            args: Parsed command line arguments

        Returns:
            Dictionary of extra kwargs
        """
        return {}


class SegmentationGenerator(BaseGenerator):
    """Base class for segmentation generators (SAM2, SAM3, etc.)."""

    def __init__(self, name: str, output_dir: str, **kwargs):
        super().__init__(name, output_dir, **kwargs)

    def save_results(
        self,
        results: Dict[str, Any],
        image_path: str,
        output_dir: str
    ) -> None:
        """Save segmentation mask as uint8 numpy array."""
        stem = Path(image_path).stem
        mask = results.get('mask')
        if mask is not None:
            np.save(osp.join(output_dir, f'{stem}.npy'), mask.astype(np.uint8))


class FeatureGenerator(BaseGenerator):
    """Base class for feature extraction generators (FeatUp, DINO, etc.)."""

    def __init__(self, name: str, output_dir: str, **kwargs):
        super().__init__(name, output_dir, **kwargs)

    def save_results(
        self,
        results: Dict[str, Any],
        image_path: str,
        output_dir: str
    ) -> None:
        """Save features as float32 numpy array."""
        stem = Path(image_path).stem
        features = results.get('features')
        if features is not None:
            np.save(osp.join(output_dir, f'{stem}.npy'), features.astype(np.float32))


class DepthGenerator(BaseGenerator):
    """Base class for depth estimation generators (Metric3D, DA3, UniDepth, etc.)."""

    def __init__(self, name: str, output_dir: str, **kwargs):
        super().__init__(name, output_dir, **kwargs)

    def save_results(
        self,
        results: Dict[str, Any],
        image_path: str,
        output_dir: str
    ) -> None:
        """Save depth map as float32 numpy array."""
        stem = Path(image_path).stem
        depth = results.get('depth')
        if depth is not None:
            np.save(osp.join(output_dir, f'{stem}.npy'), depth.astype(np.float32))


def run_generator(generator_class, **init_kwargs):
    """
    Utility function to run a generator from command line.

    Args:
        generator_class: Generator class to instantiate
        **init_kwargs: Arguments to pass to generator constructor
    """
    mp.set_start_method('spawn', force=True)
    generator = generator_class(**init_kwargs)
    generator.run()
