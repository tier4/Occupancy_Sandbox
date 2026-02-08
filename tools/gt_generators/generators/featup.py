#!/usr/bin/env python
"""
FeatUp feature generator for nuScenes dataset.

Extracts high-resolution CLIP features using FeatUp upsampler.
Output: (512, 27, 48) float32 features per image.
"""

import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import FeatureGenerator, run_generator


class FeatUpGenerator(FeatureGenerator):
    """Generate FeatUp features for nuScenes images."""

    def __init__(self):
        super().__init__(
            name='FeatUp',
            output_dir='data/nuscenes_featup',
            description='Generate FeatUp CLIP features for nuScenes'
        )

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load FeatUp model on specific GPU."""
        # Set CUDA_VISIBLE_DEVICES for torch.hub
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        device = torch.device('cuda:0')
        torch.cuda.set_device(0)

        from featup.util import norm

        upsampler = torch.hub.load(
            'mhamilton723/FeatUp', 'maskclip', use_norm=False
        ).to(device)
        upsampler.eval()

        # Store transform for use in process_image
        self.transform = T.Compose([
            T.Resize((432, 768)),
            T.ToTensor(),
            norm
        ])

        return upsampler, device

    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Extract FeatUp features from image."""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            hr_feats = model(image_tensor)
            # Pool to 27x48 (432/16 x 768/16)
            features = F.avg_pool2d(hr_feats, 16)[0].cpu().numpy()

        return {'features': features}


if __name__ == '__main__':
    run_generator(FeatUpGenerator)
