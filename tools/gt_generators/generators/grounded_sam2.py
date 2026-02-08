#!/usr/bin/env python
"""
Grounded SAM2 segmentation generator for nuScenes dataset.

Uses Grounding DINO for detection + SAM2 for segmentation.
Output: (H, W) uint8 segmentation mask with class indices 0-16.
"""

import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torchvision.ops import box_convert

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import SegmentationGenerator, run_generator

# Add project root and Grounded-SAM-2 for SAM2 imports
project_root = Path(__file__).parent.parent.parent.parent
gsam2_root = project_root / 'model_zoos' / 'Grounded-SAM-2'
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(gsam2_root))

# OCC3D Categories - maps fine-grained labels to coarse class indices
OCC3D_CATEGORIES = (
    ['barrier', 'concrete barrier', 'metal barrier', 'water barrier'],
    ['bicycle', 'bicyclist'],
    ['bus'],
    ['car'],
    ['crane'],
    ['motorcycle', 'motorcyclist'],
    ['pedestrian', 'adult', 'child'],
    ['cone'],
    ['trailer'],
    ['truck'],
    ['road'],
    ['traffic island', 'rail track', 'lake', 'river'],
    ['sidewalk'],
    ['grass', 'rolling hill', 'soil', 'sand', 'gravel'],
    ['building', 'wall', 'guard rail', 'fence', 'pole', 'drainage',
     'hydrant', 'street sign', 'traffic light'],
    ['tree', 'bush'],
    ['sky', 'empty'],
)
CLASSES = sum(OCC3D_CATEGORIES, [])
TEXT_PROMPT = '. '.join(CLASSES)
INDEX_MAPPING = [
    outer_index for outer_index, inner_list in enumerate(OCC3D_CATEGORIES)
    for _ in inner_list
]

# Model paths (relative to Grounded-SAM-2 directory)
GSAM2_DIR = Path(__file__).parent.parent.parent.parent / 'model_zoos' / 'Grounded-SAM-2'
SAM2_CHECKPOINT = str(GSAM2_DIR / 'checkpoints' / 'sam2.1_hiera_base_plus.pt')
SAM2_MODEL_CONFIG = 'configs/sam2.1/sam2.1_hiera_b+.yaml'
GROUNDING_DINO_CONFIG = str(GSAM2_DIR / 'grounding_dino' / 'groundingdino' / 'config' / 'GroundingDINO_SwinB_cfg.py')
GROUNDING_DINO_CHECKPOINT = str(GSAM2_DIR / 'gdino_checkpoints' / 'groundingdino_swinb_cogcoor.pth')


class GroundedSAM2Generator(SegmentationGenerator):
    """Generate Grounded SAM2 segmentation masks."""

    def __init__(self):
        super().__init__(
            name='Grounded-SAM2',
            output_dir='data/nuscenes_grounded_sam2',
            description='Generate Grounded SAM2 segmentation masks for nuScenes'
        )

    def add_arguments(self, parser):
        """Add SAM2-specific arguments."""
        parser.add_argument(
            '--box_threshold', type=float, default=0.35,
            help='Grounding DINO box threshold'
        )
        parser.add_argument(
            '--text_threshold', type=float, default=0.25,
            help='Grounding DINO text threshold'
        )

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load SAM2 and Grounding DINO models."""
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from grounding_dino.groundingdino.util.inference import load_model

        device = f'cuda:{gpu_id}'
        torch.cuda.set_device(gpu_id)

        # Load SAM2
        sam2_model = build_sam2(SAM2_MODEL_CONFIG, SAM2_CHECKPOINT, device=device)
        sam2_predictor = SAM2ImagePredictor(sam2_model)

        # Load Grounding DINO
        grounding_model = load_model(
            model_config_path=GROUNDING_DINO_CONFIG,
            model_checkpoint_path=GROUNDING_DINO_CHECKPOINT,
            device=device
        )

        # Enable autocast
        torch.autocast(device_type="cuda", dtype=torch.float16).__enter__()

        # Store both models
        self.sam2_predictor = sam2_predictor
        self.grounding_model = grounding_model

        return (sam2_predictor, grounding_model), torch.device(device)

    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        **kwargs
    ) -> Dict[str, Any]:
        """Process image with Grounding DINO + SAM2."""
        from grounding_dino.groundingdino.util.inference import load_image, predict

        sam2_predictor, grounding_model = model

        # Load image
        image_source, image = load_image(image_path)
        h, w, _ = image_source.shape

        # Set image for SAM2
        sam2_predictor.set_image(image_source)

        # Predict with Grounding DINO
        boxes, confidences, labels = predict(
            model=grounding_model,
            image=image,
            caption=TEXT_PROMPT,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        # Process boxes
        boxes = boxes * torch.Tensor([w, h, w, h])
        input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        # Initialize results
        results = np.zeros((h, w), dtype=np.uint8)

        if input_boxes.shape[0] != 0:
            # Predict with SAM2
            masks, scores, logits = sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=False,
            )

            # Convert shape
            if masks.ndim == 4:
                masks = masks.squeeze(1)

            # Apply masks
            for i in range(len(labels)):
                if labels[i] not in CLASSES:
                    continue
                pred = INDEX_MAPPING[CLASSES.index(labels[i])] + 1
                results[masks[i].astype(bool)] = pred

        return {'mask': results}

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        """Pass threshold arguments to workers."""
        return {
            'box_threshold': getattr(args, 'box_threshold', 0.35),
            'text_threshold': getattr(args, 'text_threshold', 0.25),
        }


if __name__ == '__main__':
    run_generator(GroundedSAM2Generator)
