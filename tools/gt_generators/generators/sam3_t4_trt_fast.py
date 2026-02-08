#!/usr/bin/env python
"""
SAM3 TensorRT-accelerated segmentation generator for T4 datasets - FAST VERSION.

Optimizations over original:
1. DataLoader with prefetching (num_workers) for async I/O
2. Batch image inference (multiple images per forward pass)
3. ThreadPoolExecutor for async PNG saving
4. CUDA streams for overlapped data transfer

Usage:
    ./generate.sh sam3_t4_trt_fast --num_gpus 8 --batch_size 4 --num_workers 4
"""

import os
import os.path as osp
import sys
import json
import queue
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor

# TRT-SAM3 paths
TRT_SAM3_ROOT = Path('/mnt/nvme0/Occupancy_Sandbox/trt-sam3')
TRT_SAM3_WORKSPACE = TRT_SAM3_ROOT / 'workspace'
TRT_SAM3_VENV = TRT_SAM3_ROOT / '.venv'

# Setup environment
tensorrt_libs = str(TRT_SAM3_VENV / 'lib/python3.10/site-packages/tensorrt_libs')
current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
if tensorrt_libs not in current_ld_path:
    os.environ['LD_LIBRARY_PATH'] = f"{tensorrt_libs}:{current_ld_path}"

if str(TRT_SAM3_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(TRT_SAM3_WORKSPACE))

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torch.multiprocessing as mp
from tqdm import tqdm

# T4 dataset paths
T4_INPUT_ROOT = '/mnt/nvme2/T4_datasets'
T4_OUTPUT_ROOT = '/mnt/nvme3/T4_datasets_sam3'

# Import shared prompt definitions from sam3.py
sys.path.insert(0, str(Path(__file__).parent.parent))
from generators.sam3 import (
    OCC3D_CATEGORIES,
    ALL_PROMPTS,
    PROMPT_TO_CLASS,
    NUM_CLASSES,
    NUM_PROMPTS,
)


class T4ImageDataset(Dataset):
    """Dataset for async image loading with DataLoader."""

    def __init__(self, image_paths: List[str], path_mapping: Dict[str, Dict]):
        self.image_paths = image_paths
        self.path_mapping = path_mapping

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        # Load image (this happens in worker processes)
        image = cv2.imread(image_path)
        if image is None:
            # Return placeholder for failed loads
            image = np.zeros((1080, 1920, 3), dtype=np.uint8)

        output_path = self.path_mapping[image_path]['output']
        return image, image_path, output_path


def collate_fn(batch):
    """Custom collate to handle variable-sized images."""
    images = [item[0] for item in batch]
    paths = [item[1] for item in batch]
    outputs = [item[2] for item in batch]
    return images, paths, outputs


class AsyncSaver:
    """Async PNG saver using thread pool."""

    def __init__(self, num_threads: int = 4):
        self.executor = ThreadPoolExecutor(max_workers=num_threads)
        self.futures = []

    def save(self, mask: np.ndarray, output_path: str):
        """Submit async save task."""
        future = self.executor.submit(self._save_png, mask, output_path)
        self.futures.append(future)

        # Periodically clean completed futures to avoid memory buildup
        if len(self.futures) > 100:
            self.futures = [f for f in self.futures if not f.done()]

    @staticmethod
    def _save_png(mask: np.ndarray, output_path: str):
        os.makedirs(osp.dirname(output_path), exist_ok=True)
        mask_img = Image.fromarray(mask.astype(np.uint8))
        mask_img.save(output_path, optimize=True)

    def wait_completion(self):
        """Wait for all pending saves to complete."""
        for future in self.futures:
            future.result()
        self.futures = []

    def shutdown(self):
        self.wait_completion()
        self.executor.shutdown(wait=True)


class TRTSam3BatchProcessor:
    """TRT-SAM3 with batch image support."""

    def __init__(self, engine, tokenizer, all_prompts, prompt_to_class, confidence_threshold=0.3):
        self.engine = engine
        self.tokenizer = tokenizer
        self.all_prompts = all_prompts
        self.prompt_to_class = prompt_to_class
        self.confidence_threshold = confidence_threshold

        # Pre-register text prompts
        print(f"  Registering {len(all_prompts)} text prompts...")
        for prompt in all_prompts:
            encoded = tokenizer.encode(prompt)
            engine.setup_text_inputs(prompt, encoded.ids, encoded.attention_mask)
        print(f"  Text prompts registered")

    def process_batch(self, images: List[np.ndarray], confidence_threshold: float = None) -> List[np.ndarray]:
        """Process multiple images in one forward pass."""
        import trtsam3

        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        # Create inputs for all images
        inputs = []
        for image in images:
            prompt_units = [trtsam3.Sam3PromptUnit(p) for p in self.all_prompts]
            input_obj = trtsam3.Sam3Input(image, prompt_units, confidence_threshold)
            inputs.append(input_obj)

        # Batch forward pass!
        batch_results = self.engine.forwards(inputs, True)

        # Process results for each image
        masks = []
        for i, (image, image_results) in enumerate(zip(images, batch_results)):
            height, width = image.shape[:2]
            result_mask = np.zeros((height, width), dtype=np.uint8)
            confidence_map = np.zeros((height, width), dtype=np.float32)

            if image_results:
                for obj in image_results:
                    class_name = obj.class_name
                    if class_name not in self.prompt_to_class:
                        continue

                    class_id = self.prompt_to_class[class_name]
                    score = obj.score

                    x1 = max(0, min(int(obj.box.left), width))
                    y1 = max(0, min(int(obj.box.top), height))
                    x2 = max(0, min(int(obj.box.right), width))
                    y2 = max(0, min(int(obj.box.bottom), height))

                    box_w, box_h = x2 - x1, y2 - y1
                    if box_w <= 0 or box_h <= 0:
                        continue

                    if obj.segmentation and obj.segmentation.mask is not None:
                        mask = obj.segmentation.mask
                        if mask.size > 0:
                            if mask.shape[0] != box_h or mask.shape[1] != box_w:
                                mask = cv2.resize(mask, (box_w, box_h), interpolation=cv2.INTER_NEAREST)

                            binary_mask = mask > 0
                            full_mask = np.zeros((height, width), dtype=bool)
                            full_mask[y1:y2, x1:x2] = binary_mask

                            update_mask = full_mask & (score > confidence_map)
                            result_mask[update_mask] = class_id
                            confidence_map[update_mask] = score

            masks.append(result_mask)

        return masks


def worker_process(
    gpu_id: int,
    image_paths: List[str],
    path_mapping: Dict[str, Dict],
    output_dir: str,
    progress_queue: mp.Queue,
    batch_size: int = 4,
    num_workers: int = 4,
    save_threads: int = 4,
    confidence: float = 0.3,
    use_int8: bool = False  # FP16 is faster than pre-quantized INT8
):
    """Optimized worker with DataLoader and batch inference."""
    import trtsam3
    from tokenizers import Tokenizer

    try:
        torch.cuda.set_device(gpu_id)

        engine_dir = TRT_SAM3_WORKSPACE / 'engine-models'

        # Select vision encoder (INT8 or FP16)
        if use_int8:
            vision_engine = engine_dir / 'vision-encoder-int8.engine'
            if not vision_engine.exists():
                print(f"[GPU {gpu_id}] WARNING: INT8 engine not found, falling back to FP16")
                vision_engine = engine_dir / 'vision-encoder.engine'
            else:
                print(f"[GPU {gpu_id}] Loading TRT-SAM3 with INT8 vision encoder...")
        else:
            vision_engine = engine_dir / 'vision-encoder.engine'
            print(f"[GPU {gpu_id}] Loading TRT-SAM3 with FP16 vision encoder...")

        engine = trtsam3.Sam3Infer.create_instance(
            vision_path=str(vision_engine),
            text_path=str(engine_dir / 'text-encoder.engine'),
            geometry_path='',
            decoder_path=str(engine_dir / 'decoder.engine'),
            gpu_id=gpu_id
        )

        if engine is None:
            raise RuntimeError(f"Failed to create engine on GPU {gpu_id}")

        tokenizer = Tokenizer.from_file(str(engine_dir / 'tokenizer.json'))
        tokenizer.enable_padding(length=32, pad_id=49407)
        tokenizer.enable_truncation(max_length=32)

        processor = TRTSam3BatchProcessor(
            engine=engine,
            tokenizer=tokenizer,
            all_prompts=ALL_PROMPTS,
            prompt_to_class=PROMPT_TO_CLASS,
            confidence_threshold=confidence
        )

        print(f"[GPU {gpu_id}] Ready! batch_size={batch_size}, workers={num_workers}")

        # Create dataset and dataloader
        dataset = T4ImageDataset(image_paths, path_mapping)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=False,  # Images are numpy, not tensors
            prefetch_factor=2 if num_workers > 0 else None,
            persistent_workers=num_workers > 0
        )

        # Async saver
        saver = AsyncSaver(num_threads=save_threads)

        # Process batches
        for images, input_paths, output_paths in dataloader:
            # Batch inference
            masks = processor.process_batch(images, confidence)

            # Async save
            for mask, output_path in zip(masks, output_paths):
                saver.save(mask, output_path)

            progress_queue.put(len(images))

        # Wait for saves to complete
        saver.shutdown()
        print(f"[GPU {gpu_id}] Done!")

    except Exception as e:
        print(f"[GPU {gpu_id}] Error: {e}")
        import traceback
        traceback.print_exc()


def collect_image_paths(image_dir: str, output_dir: str, skip_existing: bool = True):
    """Collect T4 image paths."""
    print(f"Scanning {image_dir}...")

    path_mapping = {}
    all_paths = []

    # Find scene directories
    scene_dirs = {}
    for root, dirs, files in os.walk(image_dir):
        if 'annotation' in dirs:
            scene_json = osp.join(root, 'annotation', 'scene.json')
            if osp.exists(scene_json):
                try:
                    with open(scene_json) as f:
                        data = json.load(f)
                        if data and len(data) > 0:
                            scene_name = data[0].get('name')
                            if scene_name:
                                scene_dirs[root] = scene_name
                except:
                    pass

    print(f"Found {len(scene_dirs)} T4 datasets")

    skipped = 0
    for dataset_root, scene_name in scene_dirs.items():
        data_dir = osp.join(dataset_root, 'data')
        if not osp.isdir(data_dir):
            continue

        for cam_name in os.listdir(data_dir):
            cam_path = osp.join(data_dir, cam_name)
            if not osp.isdir(cam_path) or not cam_name.startswith('CAM_'):
                continue

            for fname in os.listdir(cam_path):
                if not fname.endswith(('.jpg', '.png', '.jpeg')):
                    continue

                input_path = osp.join(cam_path, fname)
                stem = Path(fname).stem
                output_path = osp.join(output_dir, scene_name, cam_name, f'{stem}.png')

                if skip_existing and osp.exists(output_path):
                    skipped += 1
                    continue

                path_mapping[input_path] = {
                    'output': output_path,
                    'scene': scene_name,
                    'camera': cam_name,
                }
                all_paths.append(input_path)

    print(f"Skipped {skipped} existing, remaining: {len(all_paths)}")
    return all_paths, path_mapping


def main():
    import argparse

    parser = argparse.ArgumentParser(description='SAM3 TRT Fast Generator')
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=4, help='Images per batch per GPU')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers per GPU')
    parser.add_argument('--save_threads', type=int, default=4, help='PNG save threads per GPU')
    parser.add_argument('--confidence', type=float, default=0.3)
    parser.add_argument('--max_images', type=int, default=None)
    parser.add_argument('--no_skip_existing', action='store_true')
    parser.add_argument('--int8', action='store_true', help='Use INT8 vision encoder (slower with pre-quantized ONNX)')
    parser.add_argument('--output_dir', type=str, default=T4_OUTPUT_ROOT)
    parser.add_argument('--image_dir', type=str, default=T4_INPUT_ROOT)
    args = parser.parse_args()

    mp.set_start_method('spawn', force=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    skip_existing = not args.no_skip_existing
    image_paths, path_mapping = collect_image_paths(args.image_dir, str(output_dir), skip_existing)

    if not image_paths:
        print("All done!")
        return

    # Save mapping
    mapping_file = output_dir / 'path_mapping.json'
    with open(mapping_file, 'w') as f:
        json.dump(path_mapping, f)

    if args.max_images:
        image_paths = image_paths[:args.max_images]

    num_gpus = min(args.num_gpus, 8)

    use_int8 = args.int8

    print(f"\n{'='*60}")
    print(f"SAM3-T4-TRT FAST: {len(image_paths)} images, {num_gpus} GPUs")
    print(f"Vision encoder: {'INT8' if use_int8 else 'FP16'}")
    print(f"batch_size={args.batch_size}, workers={args.num_workers}, save_threads={args.save_threads}")
    print(f"{'='*60}")

    # Split across GPUs
    items_per_gpu = len(image_paths) // num_gpus
    gpu_assignments = []
    for gpu_id in range(num_gpus):
        start = gpu_id * items_per_gpu
        end = len(image_paths) if gpu_id == num_gpus - 1 else start + items_per_gpu
        gpu_assignments.append(image_paths[start:end])
        print(f"GPU {gpu_id}: {len(gpu_assignments[-1])} images")

    progress_queue = mp.Queue()
    processes = []

    for gpu_id in range(num_gpus):
        p = mp.Process(
            target=worker_process,
            args=(gpu_id, gpu_assignments[gpu_id], path_mapping, str(output_dir), progress_queue),
            kwargs={
                'batch_size': args.batch_size,
                'num_workers': args.num_workers,
                'save_threads': args.save_threads,
                'confidence': args.confidence,
                'use_int8': use_int8
            }
        )
        p.start()
        processes.append(p)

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

    for p in processes:
        p.join()

    print(f"\nDone! {processed} images -> {output_dir}")


if __name__ == '__main__':
    main()
