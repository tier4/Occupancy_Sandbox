#!/usr/bin/env python
"""
DINOv3 feature generator for nuScenes dataset.

Extracts patch-level features using DINOv3 ViT-7B backbone.
Output: (dim, H, W) float32 features per image.
"""

import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from PIL import Image

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import FeatureGenerator, run_generator

# Add DINOv3 to path
sys.path.insert(0, '/mnt/nvme3/dinov3-server/dinov3')

CHECKPOINT_PATH = '/mnt/nvme3/dinov3-server/models/backbones/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth'


class DINOv3Generator(FeatureGenerator):
    """Generate DINOv3 ViT-7B features for nuScenes images."""

    def __init__(self):
        super().__init__(
            name='DINOv3',
            output_dir='data/nuscenes_dinov3',
            description='Generate DINOv3 ViT-7B features for nuScenes'
        )

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load DINOv3 model on specific GPU."""
        from dinov3.hub.backbones import dinov3_vit7b16
        from dinov3.data.transforms import make_classification_eval_transform

        device = torch.device(f'cuda:{gpu_id}')

        model = dinov3_vit7b16(pretrained=True, weights=CHECKPOINT_PATH)
        model = model.to(device).eval()

        # Store preprocessing transform
        self.image_preprocess = make_classification_eval_transform(
            resize_size=518,
            crop_size=518
        )

        return model, device

    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Extract DINOv3 features from image."""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_preprocess(image).unsqueeze(0).to(device)

        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                output = model.forward_features(image_tensor)

                if isinstance(output, dict):
                    patch_tokens = output['x_norm_patchtokens']
                else:
                    patch_tokens = output[:, 1:]

        # Reshape to spatial
        patch_tokens = patch_tokens[0].cpu().float().numpy()
        H = W = int(patch_tokens.shape[0] ** 0.5)
        features = patch_tokens.reshape(H, W, -1).transpose(2, 0, 1)

        return {'features': features}


if __name__ == '__main__':
    run_generator(DINOv3Generator)
