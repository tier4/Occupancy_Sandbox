#!/usr/bin/env python
"""
SAM3 TensorRT-accelerated segmentation generator for nuScenes dataset.

Uses TensorRT-accelerated SAM3 for ~10x faster inference compared to PyTorch.
Requires trt-sam3 library compiled from https://github.com/leon0514/trt-sam3

Output: (H, W) uint8 segmentation mask with class indices 0-17.

Performance:
- TRT inference: ~50ms per image (vs ~500ms+ for PyTorch)
- Supports batch text prompts with memory reuse
"""

import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# TRT-SAM3 paths - set these BEFORE importing anything else
TRT_SAM3_ROOT = Path('/mnt/nvme0/Occupancy_Sandbox/trt-sam3')
TRT_SAM3_WORKSPACE = TRT_SAM3_ROOT / 'workspace'
TRT_SAM3_VENV = TRT_SAM3_ROOT / '.venv'
TRT_SAM3_BUILD = TRT_SAM3_ROOT / 'build'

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

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import SegmentationGenerator, run_generator

# Import shared prompt definitions from sam3.py
from generators.sam3 import (
    OCC3D_CATEGORIES,
    ALL_PROMPTS,
    PROMPT_TO_CLASS,
    NUM_CLASSES,
    NUM_PROMPTS,
)


class TRTSam3Processor:
    """
    TensorRT-accelerated SAM3 processor.

    Uses compiled trt-sam3 C++ library for fast inference.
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

        # Pre-register all text prompts
        print(f"  Registering {len(all_prompts)} text prompts...")
        for prompt in all_prompts:
            encoded = tokenizer.encode(prompt)
            engine.setup_text_inputs(prompt, encoded.ids, encoded.attention_mask)
        print(f"  Text prompts registered")

    def process_image(
        self,
        image: np.ndarray,
        confidence_threshold: float = None
    ) -> np.ndarray:
        """
        Process single image with all pre-registered prompts.

        Args:
            image: BGR image from cv2.imread
            confidence_threshold: Override default confidence threshold

        Returns:
            Segmentation mask (H, W) with class indices 0-17
        """
        import trtsam3

        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        height, width = image.shape[:2]

        # Initialize result and confidence maps
        results = np.zeros((height, width), dtype=np.uint8)
        confidence_map = np.zeros((height, width), dtype=np.float32)

        # Create prompt units for all text prompts
        prompt_units = []
        for prompt in self.all_prompts:
            prompt_units.append(trtsam3.Sam3PromptUnit(prompt))

        # Create input object
        input_obj = trtsam3.Sam3Input(image, prompt_units, confidence_threshold)

        # Run inference (processes all prompts efficiently)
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
                    # Resize mask to box size if needed
                    if mask.shape[0] != box_h or mask.shape[1] != box_w:
                        mask = cv2.resize(mask, (box_w, box_h), interpolation=cv2.INTER_NEAREST)

                    # Apply mask with confidence-based merging
                    binary_mask = mask > 0

                    # Create full-size mask
                    full_mask = np.zeros((height, width), dtype=bool)
                    full_mask[y1:y2, x1:x2] = binary_mask

                    # Update where this detection has higher confidence
                    update_mask = full_mask & (score > confidence_map)
                    results[update_mask] = class_id
                    confidence_map[update_mask] = score

        return results


class SAM3TRTGenerator(SegmentationGenerator):
    """Generate SAM3 segmentation masks with TensorRT acceleration."""

    def __init__(self):
        super().__init__(
            name='SAM3-TRT',
            output_dir='data/nuscenes_sam3',
            description='Generate SAM3 segmentation masks (TensorRT accelerated)'
        )

    def add_arguments(self, parser):
        """Add SAM3-TRT specific arguments."""
        parser.add_argument(
            '--engine_dir', type=str,
            default=str(TRT_SAM3_WORKSPACE / 'engine-models'),
            help='Directory containing TRT engine files'
        )
        parser.add_argument(
            '--confidence', type=float, default=0.3,
            help='Confidence threshold'
        )

    def load_model(self, gpu_id: int) -> Tuple[Any, str]:
        """Load TRT-SAM3 engine on specific GPU."""
        import trtsam3
        from tokenizers import Tokenizer

        print(f"[GPU {gpu_id}] Loading TRT-SAM3 engine...")

        engine_dir = TRT_SAM3_WORKSPACE / 'engine-models'

        # Create inference engine
        engine = trtsam3.Sam3Infer.create_instance(
            vision_path=str(engine_dir / 'vision-encoder.engine'),
            text_path=str(engine_dir / 'text-encoder.engine'),
            geometry_path='',  # Not using geometry encoder
            decoder_path=str(engine_dir / 'decoder.engine'),
            gpu_id=gpu_id
        )

        if engine is None:
            raise RuntimeError(f"Failed to create TRT-SAM3 engine on GPU {gpu_id}")

        # Load tokenizer
        tokenizer = Tokenizer.from_file(str(engine_dir / 'tokenizer.json'))
        tokenizer.enable_padding(length=32, pad_id=49407)
        tokenizer.enable_truncation(max_length=32)

        # Create processor
        processor = TRTSam3Processor(
            engine=engine,
            tokenizer=tokenizer,
            all_prompts=ALL_PROMPTS,
            prompt_to_class=PROMPT_TO_CLASS,
            confidence_threshold=0.3
        )

        print(f"[GPU {gpu_id}] Ready! ({NUM_PROMPTS} prompts, {NUM_CLASSES} classes)")

        return processor, f'cuda:{gpu_id}'

    def process_image(
        self,
        model: Any,
        device: str,
        image_path: str,
        confidence: float = 0.3,
        **kwargs
    ) -> Dict[str, Any]:
        """Process image with TRT-SAM3 processor."""
        processor = model

        # Load image as BGR (cv2 format expected by trt-sam3)
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # Process with TRT processor
        mask = processor.process_image(image, confidence_threshold=confidence)

        return {'mask': mask}

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        """Pass confidence threshold to workers."""
        return {'confidence': getattr(args, 'confidence', 0.3)}

    def setup_gpu(self, gpu_id: int) -> None:
        """Setup GPU-specific environment."""
        # Set up library paths for TRT
        tensorrt_libs = str(TRT_SAM3_VENV / 'lib/python3.10/site-packages/tensorrt_libs')

        current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
        if tensorrt_libs not in current_ld_path:
            os.environ['LD_LIBRARY_PATH'] = f"{tensorrt_libs}:{current_ld_path}"

        # Add trtsam3 module path
        trtsam3_so = str(TRT_SAM3_WORKSPACE / 'trtsam3.cpython-310-x86_64-linux-gnu.so')
        if str(TRT_SAM3_WORKSPACE) not in sys.path:
            sys.path.insert(0, str(TRT_SAM3_WORKSPACE))


if __name__ == '__main__':
    # Environment already set at module import time
    run_generator(SAM3TRTGenerator)
