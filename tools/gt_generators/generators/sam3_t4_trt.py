#!/usr/bin/env python
"""
SAM3 TensorRT-accelerated segmentation generator for T4 datasets.

Uses TensorRT-accelerated SAM3 with batch text prompts for maximum efficiency.
Key optimization: All text prompts processed in ONE forward pass, sharing
the same vision encoder output (memory reuse).

Input structure:
    /mnt/nvme2/T4_datasets/{date}/dag_local_rosbag.../t4_datasets/{scene_name}/data/{CAM}/{NNNNN}.jpg

Output structure:
    /mnt/nvme3/T4_datasets_sam3/{scene_name}/{CAM}/{NNNNN}.png

Performance:
- TRT inference: ~50ms per image (vs ~500ms+ for PyTorch)
- Batch text prompts with shared vision features

Usage:
    ./generate.sh sam3_t4_trt --num_gpus 8
"""

import os
import os.path as osp
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

# TRT-SAM3 paths - set these BEFORE importing anything else
TRT_SAM3_ROOT = Path('/mnt/nvme0/Occupancy_Sandbox/trt-sam3')
TRT_SAM3_WORKSPACE = TRT_SAM3_ROOT / 'workspace'
TRT_SAM3_VENV = TRT_SAM3_ROOT / '.venv'

# Setup environment for TRT-SAM3
tensorrt_libs = str(TRT_SAM3_VENV / 'lib/python3.10/site-packages/tensorrt_libs')
current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
if tensorrt_libs not in current_ld_path:
    os.environ['LD_LIBRARY_PATH'] = f"{tensorrt_libs}:{current_ld_path}"

# Add trtsam3 module path
if str(TRT_SAM3_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(TRT_SAM3_WORKSPACE))

import cv2
import numpy as np
from PIL import Image

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import SegmentationGenerator, run_generator

# T4 dataset paths
T4_INPUT_ROOT = '/mnt/nvme2/T4_datasets'
T4_OUTPUT_ROOT = '/mnt/nvme3/T4_datasets_sam3'  # PNG output

# Import shared prompt definitions from sam3.py
from generators.sam3 import (
    OCC3D_CATEGORIES,
    ALL_PROMPTS,
    PROMPT_TO_CLASS,
    NUM_CLASSES,
    NUM_PROMPTS,
)


class TRTSam3BatchProcessor:
    """
    TensorRT-accelerated SAM3 processor with batch text prompt support.

    Key optimization: All text prompts are processed in ONE forward pass,
    sharing the same vision encoder output. This is the "批处理和内存复用"
    feature from trt-sam3.
    """

    def __init__(
        self,
        engine,
        tokenizer,
        all_prompts: List[str],
        prompt_to_class: Dict[str, int],
        confidence_threshold: float = 0.3
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.all_prompts = all_prompts
        self.prompt_to_class = prompt_to_class
        self.confidence_threshold = confidence_threshold

        # Pre-register ALL text prompts once
        print(f"  Registering {len(all_prompts)} text prompts...")
        for prompt in all_prompts:
            encoded = tokenizer.encode(prompt)
            engine.setup_text_inputs(prompt, encoded.ids, encoded.attention_mask)
        print(f"  Text prompts registered (batch mode enabled)")

    def process_image(
        self,
        image: np.ndarray,
        confidence_threshold: float = None
    ) -> np.ndarray:
        """
        Process single image with ALL prompts in ONE batch forward pass.

        This uses trt-sam3's batch processing feature:
        - Vision encoder runs ONCE
        - All text prompts share the same vision features
        - Decoder processes all prompts efficiently
        """
        import trtsam3

        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        height, width = image.shape[:2]

        # Initialize result and confidence maps
        results = np.zeros((height, width), dtype=np.uint8)
        confidence_map = np.zeros((height, width), dtype=np.float32)

        # Create ALL prompt units at once - this enables batch processing
        prompt_units = [trtsam3.Sam3PromptUnit(p) for p in self.all_prompts]

        # Create input with ALL prompts - single forward pass!
        input_obj = trtsam3.Sam3Input(image, prompt_units, confidence_threshold)

        # Run batch inference - vision features are computed ONCE and reused
        batch_results = self.engine.forwards([input_obj], True)

        if not batch_results or len(batch_results) == 0:
            return results

        image_results = batch_results[0]

        # Process each detection
        for obj in image_results:
            class_name = obj.class_name
            if class_name not in self.prompt_to_class:
                continue

            class_id = self.prompt_to_class[class_name]
            score = obj.score

            # Get box coordinates
            x1 = max(0, min(int(obj.box.left), width))
            y1 = max(0, min(int(obj.box.top), height))
            x2 = max(0, min(int(obj.box.right), width))
            y2 = max(0, min(int(obj.box.bottom), height))

            box_w = x2 - x1
            box_h = y2 - y1

            if box_w <= 0 or box_h <= 0:
                continue

            # Get mask if available
            if obj.segmentation and obj.segmentation.mask is not None:
                mask = obj.segmentation.mask
                if mask.size > 0:
                    if mask.shape[0] != box_h or mask.shape[1] != box_w:
                        mask = cv2.resize(mask, (box_w, box_h), interpolation=cv2.INTER_NEAREST)

                    binary_mask = mask > 0
                    full_mask = np.zeros((height, width), dtype=bool)
                    full_mask[y1:y2, x1:x2] = binary_mask

                    update_mask = full_mask & (score > confidence_map)
                    results[update_mask] = class_id
                    confidence_map[update_mask] = score

        return results


class SAM3T4TRTGenerator(SegmentationGenerator):
    """SAM3 TRT-accelerated segmentation for T4 datasets."""

    DEFAULT_IMAGE_DIR = T4_INPUT_ROOT
    DEFAULT_NUM_GPUS = 8

    def __init__(self):
        super().__init__(
            name='SAM3-T4-TRT',
            output_dir=T4_OUTPUT_ROOT,
            description='Generate SAM3 segmentation for T4 datasets (TRT accelerated)'
        )
        self.path_mapping = {}

    def add_arguments(self, parser):
        parser.add_argument('--confidence', type=float, default=0.3)
        parser.add_argument('--cameras', type=str, nargs='+', default=None,
                           help='Cameras to process (default: all)')

    def collect_image_paths(
        self,
        image_dir: str,
        output_dir: str,
        skip_existing: bool = True,
        camera_filter: Optional[List[str]] = None,
    ) -> List[str]:
        """Collect T4 image paths, skipping existing results in nvme3."""
        print(f"Scanning {image_dir}...")
        print(f"Checking existing in: {output_dir}")
        print(f"Results will be saved to: {output_dir}")

        all_paths = []
        self.path_mapping = {}

        # Find all t4_dataset directories with scene.json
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

        print(f"Found {len(scene_dirs)} T4 datasets with scene.json")

        skipped = 0

        for dataset_root, scene_name in scene_dirs.items():
            data_dir = osp.join(dataset_root, 'data')
            if not osp.isdir(data_dir):
                continue

            for cam_name in os.listdir(data_dir):
                cam_path = osp.join(data_dir, cam_name)
                if not osp.isdir(cam_path) or not cam_name.startswith('CAM_'):
                    continue

                if camera_filter and cam_name not in camera_filter:
                    continue

                for fname in os.listdir(cam_path):
                    if not fname.endswith(('.jpg', '.png', '.jpeg')):
                        continue

                    input_path = osp.join(cam_path, fname)
                    stem = Path(fname).stem

                    # Output path (nvme3, .png format)
                    output_path = osp.join(output_dir, scene_name, cam_name, f'{stem}.png')

                    # Skip if already exists
                    if skip_existing and osp.exists(output_path):
                        skipped += 1
                        continue

                    self.path_mapping[input_path] = {
                        'output': output_path,
                        'scene': scene_name,
                        'camera': cam_name,
                        'frame': stem,
                    }
                    all_paths.append(input_path)

        total = len(all_paths) + skipped
        scenes = set(v['scene'] for v in self.path_mapping.values())
        cameras = set(v['camera'] for v in self.path_mapping.values())

        print(f"Found {total} total images, {len(scenes)} scenes")
        print(f"Cameras: {sorted(cameras)}")
        print(f"Skipped {skipped} existing (PNG)")
        print(f"Remaining to process: {len(all_paths)}")

        return all_paths

    def save_results(self, results: Dict[str, Any], image_path: str, output_dir: str):
        """Save as PNG for compression (~160x smaller than npy)."""
        output_path = self.path_mapping[image_path]['output']
        os.makedirs(osp.dirname(output_path), exist_ok=True)
        if results.get('mask') is not None:
            mask_img = Image.fromarray(results['mask'].astype(np.uint8))
            mask_img.save(output_path, optimize=True)

    def load_model(self, gpu_id: int) -> Tuple[Any, str]:
        """Load TRT-SAM3 engine with batch processing."""
        import trtsam3
        from tokenizers import Tokenizer

        print(f"[GPU {gpu_id}] Loading TRT-SAM3 engine...")

        engine_dir = TRT_SAM3_WORKSPACE / 'engine-models'

        engine = trtsam3.Sam3Infer.create_instance(
            vision_path=str(engine_dir / 'vision-encoder.engine'),
            text_path=str(engine_dir / 'text-encoder.engine'),
            geometry_path='',
            decoder_path=str(engine_dir / 'decoder.engine'),
            gpu_id=gpu_id
        )

        if engine is None:
            raise RuntimeError(f"Failed to create TRT-SAM3 engine on GPU {gpu_id}")

        tokenizer = Tokenizer.from_file(str(engine_dir / 'tokenizer.json'))
        tokenizer.enable_padding(length=32, pad_id=49407)
        tokenizer.enable_truncation(max_length=32)

        # Create batch processor
        processor = TRTSam3BatchProcessor(
            engine=engine,
            tokenizer=tokenizer,
            all_prompts=ALL_PROMPTS,
            prompt_to_class=PROMPT_TO_CLASS,
            confidence_threshold=0.3
        )

        print(f"[GPU {gpu_id}] Ready! ({NUM_PROMPTS} prompts in batch mode, {NUM_CLASSES} classes)")

        return processor, f'cuda:{gpu_id}'

    def process_image(self, model: Any, device: str, image_path: str,
                      confidence: float = 0.3, **kwargs) -> Dict[str, Any]:
        """Process image with batch TRT-SAM3."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        mask = model.process_image(image, confidence_threshold=confidence)
        return {'mask': mask}

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        return {'confidence': getattr(args, 'confidence', 0.3)}

    def run(self, args=None):
        import torch.multiprocessing as mp
        from tqdm import tqdm

        if args is None:
            parser = self.create_parser()
            args = parser.parse_args()

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        camera_filter = getattr(args, 'cameras', None)
        skip_existing = not args.no_skip_existing

        image_paths = self.collect_image_paths(
            args.image_dir, str(output_dir), skip_existing, camera_filter
        )

        if not image_paths:
            print("All done!")
            return

        # Save mapping
        mapping_file = output_dir / 'path_mapping.json'
        with open(mapping_file, 'w') as f:
            json.dump(self.path_mapping, f)
        print(f"Mapping: {mapping_file}")

        if args.max_images:
            image_paths = image_paths[:args.max_images]
            print(f"Limited to {args.max_images} images")

        num_gpus = min(args.num_gpus, 8)  # Max 8 GPUs
        print(f"\n{'='*60}")
        print(f"{self.name}: {len(image_paths)} images, {num_gpus} GPUs")
        print(f"Batch mode: {NUM_PROMPTS} prompts processed per image")
        print(f"{'='*60}")

        gpu_assignments = self.split_across_gpus(image_paths, num_gpus)
        for i, p in enumerate(gpu_assignments):
            print(f"GPU {i}: {len(p)} images")

        extra_kwargs = self.get_worker_kwargs(args)
        progress_queue = mp.Queue()
        processes = []

        for gpu_id in range(num_gpus):
            p = mp.Process(target=self.worker_process,
                          args=(gpu_id, gpu_assignments[gpu_id], str(output_dir), progress_queue),
                          kwargs=extra_kwargs)
            p.start()
            processes.append(p)

        pbar = tqdm(total=len(image_paths), desc="Processing")
        processed = 0
        while processed < len(image_paths):
            try:
                processed += progress_queue.get(timeout=1)
                pbar.update(1)
            except:
                if all(not p.is_alive() for p in processes):
                    break
        pbar.close()

        for p in processes:
            p.join()

        print(f"\nDone! {processed} images -> {output_dir}")


if __name__ == '__main__':
    run_generator(SAM3T4TRTGenerator)
