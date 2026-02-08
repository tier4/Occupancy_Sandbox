#!/usr/bin/env python
"""
DINOv3CLIP feature generator for nuScenes dataset.

Uses DINOv3-ViT-B + PixelAdapter to get CLIP-aligned features.
This provides pixel-level text alignment unlike raw DINOtxt.

Architecture:
    DINOv3 ViT-B/16 → patch tokens (768-dim) → PixelAdapter → CLIP-aligned (768-dim)

Output:
    - {image}.npy: (768, 27, 48) float32 CLIP-aligned features
"""

import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from transformers import AutoModel

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import FeatureGenerator, run_generator

# DINOv3CLIP components (PixelAdapter)
sys.path.insert(0, '/mnt/nvme0/Occupancy_Sandbox/dinov3clip')
from dinov3clip.segmentation.models import PixelAdapter


class DINOv3CLIPGenerator(FeatureGenerator):
    """Generate DINOv3CLIP features for nuScenes images."""

    # Model configuration - using DINOv3-ViT-B/16 (768-dim)
    DINO_MODEL_ID = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
    ADAPTER_CHECKPOINT = '/mnt/nvme0/Occupancy_Sandbox/dinov3clip/pixel_adapter_ema_ep30.pt'
    ADAPTER_WIDTH = 2048  # From dinov3clip default config
    CLIP_DIM = 768  # CLIP ViT-L/14 dimension
    PATCH_SIZE = 16  # DINOv3 ViT-B/16 uses patch_size=16
    NUM_REGISTER_TOKENS = 4  # DINOv3 has 4 register tokens

    def __init__(self):
        super().__init__(
            name='DINOv3CLIP',
            output_dir='data/nuscenes_dinov3clip',
            description='Generate DINOv3CLIP features (CLIP-aligned DINOv3)'
        )
        self.target_size = (432, 768)  # Input size
        self.output_size = (27, 48)  # Output feature map size (match FeatUp)

    def add_arguments(self, parser):
        """Add DINOv2CLIP-specific arguments."""
        parser.add_argument(
            '--no_normalize', action='store_true',
            help='Skip L2 normalization of features'
        )

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load DINOv3 + PixelAdapter on specific GPU."""
        device = torch.device(f'cuda:{gpu_id}')

        # Load DINOv3 backbone
        print(f"[GPU {gpu_id}] Loading DINOv3 backbone: {self.DINO_MODEL_ID}")
        dino = AutoModel.from_pretrained(self.DINO_MODEL_ID, trust_remote_code=True)
        dino = dino.to(device).eval()
        dino.requires_grad_(False)
        dino_hidden = dino.config.hidden_size  # 768

        # Load PixelAdapter from segmentation checkpoint (EMA weights)
        print(f"[GPU {gpu_id}] Loading PixelAdapter from: {self.ADAPTER_CHECKPOINT}")
        ckpt = torch.load(self.ADAPTER_CHECKPOINT, map_location='cpu')

        pixel_adapter = PixelAdapter(
            in_dim=dino_hidden,
            out_dim=self.CLIP_DIM,
            width=self.ADAPTER_WIDTH
        ).to(device)

        # Use EMA weights (better than regular weights)
        pixel_adapter.load_state_dict(ckpt['ema_pixel_adapter'])
        pixel_adapter.eval()

        # Image preprocessing
        self.image_preprocess = transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Return both models as a tuple
        return (dino, pixel_adapter), device

    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        no_normalize: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """Extract DINOv2CLIP features from image."""
        dino, pixel_adapter = model

        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_preprocess(image).unsqueeze(0).to(device)

        # DINOv3 output size (patch_size=16)
        H_dino = self.target_size[0] // self.PATCH_SIZE  # 27
        W_dino = self.target_size[1] // self.PATCH_SIZE  # 48

        with torch.no_grad():
            # Extract DINOv3 patch features
            out = dino(pixel_values=image_tensor, return_dict=True)
            # Remove CLS (1) + register tokens (4) = skip first 5 tokens
            tokens = out.last_hidden_state[:, 1 + self.NUM_REGISTER_TOKENS:]  # [1, H*W, 768]

            # Reshape to spatial format
            fmap = tokens.view(1, H_dino, W_dino, -1).permute(0, 3, 1, 2).contiguous()
            # fmap: [1, 768, 27, 48] - exactly matches target size with patch_size=16

            # Apply PixelAdapter to map to CLIP space
            pix = pixel_adapter(fmap)  # [1, 768, 27, 48]

            # Ensure output size matches (no-op if already 27x48)
            if pix.shape[2:] != self.output_size:
                pix = F.interpolate(pix, size=self.output_size, mode='bilinear', align_corners=False)
            # pix: [1, 768, 27, 48]

            # L2 normalize (standard for CLIP features)
            if not no_normalize:
                pix = F.normalize(pix, p=2, dim=1)

            features = pix[0].cpu().float().numpy()  # [768, 27, 48]

        return {'features': features}

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        """Pass arguments to workers."""
        return {'no_normalize': getattr(args, 'no_normalize', False)}


if __name__ == '__main__':
    run_generator(DINOv3CLIPGenerator)
