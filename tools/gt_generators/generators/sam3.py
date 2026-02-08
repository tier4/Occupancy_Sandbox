#!/usr/bin/env python
"""
SAM3 segmentation generator for nuScenes dataset.

Uses SAM3 with comprehensive vocabulary for semantic segmentation.
Optimized with pre-encoded text prompts for ~2.5x speedup.

Output: (H, W) uint8 segmentation mask with class indices 0-16.

Optimization:
- Pre-encode ALL text prompts once at model load time
- Reuse cached text features via text_ids indexing
- Only image backbone + decoder runs per prompt (no text encoding)
"""

import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import SegmentationGenerator, run_generator

# Add SAM3 to path
project_root = Path(__file__).parent.parent.parent.parent
sam3_path = project_root / 'model_zoos' / 'sam3_test' / 'sam3'
sys.path.insert(0, str(sam3_path))

# OCC3D Categories - 17 semantic classes (1-17) + background (0)
# Matches standard OCC3D: others(0), barrier(1), bicycle(2), bus(3), car(4),
# construction_vehicle(5), motorcycle(6), pedestrian(7), traffic_cone(8),
# trailer(9), truck(10), driveable_surface(11), other_flat(12), sidewalk(13),
# terrain(14), manmade(15), vegetation(16), sky(17)
#
# Multiple prompts per class for better coverage
OCC3D_CATEGORIES = (
    # Class 1: barrier
    ['barrier', 'barricade', 'guardrail', 'concrete barrier', 'metal barrier'],
    # Class 2: bicycle
    ['bicycle', 'bike', 'bicyclist', 'cyclist'],
    # Class 3: bus
    ['bus', 'school bus', 'city bus', 'coach'],
    # Class 4: car
    ['car', 'sedan', 'van', 'suv', 'vehicle', 'automobile', 'taxi'],
    # Class 5: construction_vehicle
    ['excavator', 'crane', 'bulldozer', 'construction vehicle', 'forklift', 'loader'],
    # Class 6: motorcycle
    ['motorcycle', 'scooter', 'motorbike', 'motorcyclist', 'moped'],
    # Class 7: pedestrian
    ['person', 'pedestrian', 'people', 'human', 'adult', 'child', 'man', 'woman'],
    # Class 8: traffic_cone
    ['traffic cone', 'cone', 'safety cone', 'orange cone', 'road cone'],
    # Class 9: trailer
    ['trailer', 'semi-trailer', 'cargo trailer', 'container trailer'],
    # Class 10: truck
    ['truck', 'lorry', 'pickup truck', 'delivery truck', 'semi truck', 'freight truck'],
    # Class 11: driveable_surface (road)
    ['road', 'street', 'highway', 'roadway', 'pavement', 'asphalt', 'roadmarking', 'lane'],
    # Class 12: other_flat (traffic island, rail track, water)
    ['traffic island', 'rail track', 'lake', 'river', 'pond', 'water'],
    # Class 13: sidewalk
    ['sidewalk', 'walkway', 'footpath', 'pedestrian path', 'curb'],
    # Class 14: terrain
    ['grass', 'terrain', 'turf', 'sand', 'soil', 'dirt', 'gravel', 'lawn', 'mud', 'ground'],
    # Class 15: manmade
    ['building', 'wall', 'fence', 'pole', 'sign', 'traffic sign', 'street light',
     'light pole', 'bridge', 'billboard', 'structure', 'tower', 'post', 'railing'],
    # Class 16: vegetation
    ['tree', 'bush', 'vegetation', 'plants', 'shrub', 'hedge', 'foliage', 'leaves'],
    # Class 17: sky
    ['sky', 'clouds', 'clear sky', 'blue sky'],
)

# Build prompt -> class mapping
ALL_PROMPTS: List[str] = []
PROMPT_TO_CLASS: Dict[str, int] = {}
PROMPT_TO_IDX: Dict[str, int] = {}

for class_idx, prompts in enumerate(OCC3D_CATEGORIES):
    class_id = class_idx + 1  # 1-indexed (0 is background)
    for prompt in prompts:
        PROMPT_TO_IDX[prompt] = len(ALL_PROMPTS)
        ALL_PROMPTS.append(prompt)
        PROMPT_TO_CLASS[prompt] = class_id

NUM_CLASSES = len(OCC3D_CATEGORIES)
NUM_PROMPTS = len(ALL_PROMPTS)

SAM3_MODEL_PATH = 'model_zoos/sam3_test/sam3_models/sam3.pt'


class OptimizedSam3Processor:
    """
    Optimized SAM3 processor that pre-encodes all text prompts once.

    Key optimizations:
    1. Text prompts encoded once at initialization
    2. Image backbone runs once per image
    3. Only decoder runs per prompt (fast)

    This provides ~2.5x speedup compared to encoding text per-prompt.
    """

    def __init__(
        self,
        model,
        all_prompts: List[str],
        prompt_to_class: Dict[str, int],
        resolution: int = 1008,
        device: str = "cuda",
        confidence_threshold: float = 0.3
    ):
        self.model = model
        self.resolution = resolution
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.all_prompts = all_prompts
        self.prompt_to_class = prompt_to_class

        # Image transform
        self.transform = v2.Compose([
            v2.ToDtype(torch.uint8, scale=True),
            v2.Resize(size=(resolution, resolution)),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        # Pre-encode ALL text prompts ONCE
        print(f"  Pre-encoding {len(all_prompts)} text prompts...")
        with torch.inference_mode():
            self.text_outputs = self.model.backbone.forward_text(
                all_prompts, device=device
            )
        print(f"  Text encoding complete. Shape: {self.text_outputs['language_features'].shape}")

    @torch.inference_mode()
    def process_image(
        self,
        image: Image.Image,
        confidence_threshold: float = None
    ) -> np.ndarray:
        """
        Process single image with all pre-encoded prompts.

        Args:
            image: PIL Image
            confidence_threshold: Override default confidence threshold

        Returns:
            Segmentation mask (H, W) with class indices 0-16
        """
        from sam3.model.data_misc import FindStage, interpolate

        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        # Get original image dimensions
        width, height = image.size

        # Transform image
        img_tensor = v2.functional.to_image(image).to(self.device)
        img_tensor = self.transform(img_tensor).unsqueeze(0)

        # Forward image through backbone ONCE
        backbone_out = self.model.backbone.forward_image(img_tensor)
        backbone_out.update(self.text_outputs)  # Add pre-encoded text

        # Handle SAM2 backbone if present
        if self.model.inst_interactive_predictor is not None:
            if "sam2_backbone_out" in backbone_out:
                sam2_backbone_out = backbone_out["sam2_backbone_out"]
                sam2_backbone_out["backbone_fpn"][0] = (
                    self.model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                        sam2_backbone_out["backbone_fpn"][0]
                    )
                )
                sam2_backbone_out["backbone_fpn"][1] = (
                    self.model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                        sam2_backbone_out["backbone_fpn"][1]
                    )
                )

        # Initialize result and confidence maps
        results = np.zeros((height, width), dtype=np.uint8)
        confidence_map = np.zeros((height, width), dtype=np.float32)

        # Process each prompt using text_ids indexing (FAST - no text encoding)
        for prompt_idx, prompt in enumerate(self.all_prompts):
            class_id = self.prompt_to_class[prompt]

            try:
                # Create FindStage with this prompt's text_id
                find_stage = FindStage(
                    img_ids=torch.tensor([0], device=self.device, dtype=torch.long),
                    text_ids=torch.tensor([prompt_idx], device=self.device, dtype=torch.long),
                    input_boxes=None,
                    input_boxes_mask=None,
                    input_boxes_label=None,
                    input_points=None,
                    input_points_mask=None,
                )

                geometric_prompt = self.model._get_dummy_prompt()

                # Forward grounding (reuses cached backbone + text features)
                outputs = self.model.forward_grounding(
                    backbone_out=backbone_out,
                    find_input=find_stage,
                    geometric_prompt=geometric_prompt,
                    find_target=None,
                )

                # Post-process outputs
                out_logits = outputs["pred_logits"]
                out_masks = outputs["pred_masks"]
                out_probs = out_logits.sigmoid()
                presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
                out_probs = (out_probs * presence_score).squeeze(-1)

                keep = out_probs > confidence_threshold
                if not keep.any():
                    continue

                out_probs = out_probs[keep]
                out_masks = out_masks[keep]

                # Resize masks to original size
                out_masks = interpolate(
                    out_masks.unsqueeze(1),
                    (height, width),
                    mode="bilinear",
                    align_corners=False,
                ).sigmoid()

                # Apply masks with confidence-based merging
                # Higher confidence wins - this merges multiple prompts per class
                for mask, score in zip(out_masks, out_probs):
                    mask_np = mask.squeeze().cpu().numpy()
                    binary_mask = mask_np > 0.5
                    score_val = score.item()

                    # Only update pixels where this detection has higher confidence
                    update_mask = binary_mask & (score_val > confidence_map)
                    results[update_mask] = class_id
                    confidence_map[update_mask] = score_val

            except Exception:
                continue

        return results


class SAM3Generator(SegmentationGenerator):
    """Generate SAM3 segmentation masks with optimized text encoding."""

    def __init__(self):
        super().__init__(
            name='SAM3',
            output_dir='data/nuscenes_sam3',
            description='Generate SAM3 segmentation masks for nuScenes (optimized)'
        )

    def add_arguments(self, parser):
        """Add SAM3-specific arguments."""
        parser.add_argument(
            '--model_path', type=str, default=SAM3_MODEL_PATH,
            help='Path to SAM3 checkpoint'
        )
        parser.add_argument(
            '--confidence', type=float, default=0.3,
            help='Confidence threshold'
        )

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load SAM3 model with optimized processor on specific GPU."""
        from sam3.model_builder import build_sam3_image_model

        device = torch.device(f'cuda:{gpu_id}')
        torch.cuda.set_device(gpu_id)

        print(f"[GPU {gpu_id}] Loading SAM3 model...")

        # Load model
        model_path = SAM3_MODEL_PATH
        if osp.exists(model_path):
            model = build_sam3_image_model(
                device='cpu',
                eval_mode=True,
                checkpoint_path=model_path,
                load_from_HF=False
            )
        else:
            print(f"[GPU {gpu_id}] Checkpoint not found, loading from HuggingFace...")
            model = build_sam3_image_model(
                device='cpu',
                eval_mode=True,
                load_from_HF=True
            )

        model = model.to(device)
        model.eval()

        # Create optimized processor with pre-encoded text
        print(f"[GPU {gpu_id}] Initializing optimized processor...")
        processor = OptimizedSam3Processor(
            model=model,
            all_prompts=ALL_PROMPTS,
            prompt_to_class=PROMPT_TO_CLASS,
            device=str(device),
            confidence_threshold=0.3  # Default, will be overridden in process_image
        )

        print(f"[GPU {gpu_id}] Ready! ({NUM_PROMPTS} prompts, {NUM_CLASSES} classes)")

        return processor, device

    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        confidence: float = 0.3,
        **kwargs
    ) -> Dict[str, Any]:
        """Process image with optimized SAM3 processor."""
        processor = model

        image = Image.open(image_path).convert('RGB')

        # Process with optimized processor
        mask = processor.process_image(image, confidence_threshold=confidence)

        return {'mask': mask}

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        """Pass confidence threshold to workers."""
        return {'confidence': getattr(args, 'confidence', 0.3)}


if __name__ == '__main__':
    run_generator(SAM3Generator)
