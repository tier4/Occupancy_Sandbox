#!/usr/bin/env python
"""
DINOtxt feature generator for nuScenes dataset.

Extracts visual features using DINOv3 ViT-L backbone.

IMPORTANT: Uses backbone_patch_tokens (raw ViT features), NOT patch_tokens (after head).
The VisionHead projection destroys spatial consistency (131% L2 variance vs 5% for backbone).
Backbone features have better spatial structure for downstream PCA/semantic learning.

Output:
  - {image}.npy: (1024, 27, 48) float32 visual features (backbone)
  - {image}_text_sim.npy: (21, 27, 48) float32 text similarity maps (optional, for reference)
"""

import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Add parent to path for base_generator
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import FeatureGenerator, run_generator

# Add DINOv3 to path
sys.path.insert(0, '/mnt/nvme3/dinov3-server/dinov3')
os.environ['TORCH_HOME'] = '/mnt/nvme3/dinov3-server/models/'

# 21 fine-grained text prompts for open-vocabulary segmentation.
# Canonical source: tools/constants.py :: TEXT_PROMPTS_21
TEXT_PROMPTS = [
    "barrier", "bicycle", "bus", "car", "construction vehicle",
    "motorcycle", "person", "cone", "trailer", "truck",
    "road", "sidewalk", "terrain", "grass",
    "building", "wall", "fence", "pole", "sign",
    "vegetation", "sky",
]


class DINOtxtGenerator(FeatureGenerator):
    """Generate DINOtxt features and text similarity maps."""

    def __init__(self):
        super().__init__(
            name='DINOtxt',
            output_dir='data/nuscenes_dinotxt',
            description='Generate DINOtxt features with text similarity maps'
        )
        self.target_size = (432, 768)  # Match FeatUp resolution
        self.patch_size = 16

    def add_arguments(self, parser):
        """Add DINOtxt-specific arguments."""
        parser.add_argument(
            '--text_sim_only', action='store_true',
            help='Only generate text_sim files (skip visual features)'
        )

    def get_output_files(self, image_path: str) -> List[str]:
        """Get output file stems - both visual and text_sim."""
        stem = Path(image_path).stem
        return [stem, f'{stem}_text_sim']

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        """Load DINOtxt model on specific GPU."""
        from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l

        device = torch.device(f'cuda:{gpu_id}')
        model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=True)
        model = model.to(device).eval()

        # Pre-encode text prompts
        with torch.no_grad():
            tokenized = tokenizer.tokenize(TEXT_PROMPTS).to(device)
            text_features = model.encode_text(tokenized)  # [21, 2048]
            # Extract text-aligned portion (second half)
            text_aligned = text_features[:, 1024:]  # [21, 1024]
            self.text_norm = F.normalize(text_aligned, p=2, dim=1)

        self.tokenizer = tokenizer

        # Image preprocessing
        self.image_preprocess = transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        return model, device

    def process_image(
        self,
        model: Any,
        device: torch.device,
        image_path: str,
        text_sim_only: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """Extract DINOtxt features and text similarity."""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_preprocess(image).unsqueeze(0).to(device)

        H = self.target_size[0] // self.patch_size  # 27
        W = self.target_size[1] // self.patch_size  # 48

        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                # Extract patch features - use backbone_patch_tokens (3rd return value)
                # NOT patch_tokens which goes through VisionHead and destroys spatial consistency
                _, _, backbone_patch_tokens = model.encode_image_with_patch_tokens(image_tensor)
                # backbone_patch_tokens: [1, num_patches, 1024]

                # Compute text similarity using backbone features
                # Note: This is for reference only - backbone features don't directly align
                # with text at pixel level (only mean-pooled features align during training)
                patch_norm = F.normalize(backbone_patch_tokens[0], p=2, dim=-1)
                similarity = torch.einsum("nd,cd->nc", patch_norm, self.text_norm)
                # similarity: [num_patches, 21]

        results = {}

        # Text similarity maps: (21, 27, 48) - for reference/visualization only
        text_sim = similarity.cpu().float().numpy()
        text_sim_map = text_sim.reshape(H, W, -1).transpose(2, 0, 1)
        results['text_sim'] = text_sim_map

        # Visual features: (1024, 27, 48) - raw backbone features with good spatial consistency
        if not text_sim_only:
            patch_features = backbone_patch_tokens[0].cpu().float().numpy()
            features = patch_features.reshape(H, W, -1).transpose(2, 0, 1)
            results['features'] = features

        return results

    def save_results(
        self,
        results: Dict[str, Any],
        image_path: str,
        output_dir: str
    ) -> None:
        """Save both visual features and text similarity maps."""
        stem = Path(image_path).stem

        # Save text similarity
        if 'text_sim' in results:
            np.save(osp.join(output_dir, f'{stem}_text_sim.npy'),
                    results['text_sim'].astype(np.float32))

        # Save visual features
        if 'features' in results:
            np.save(osp.join(output_dir, f'{stem}.npy'),
                    results['features'].astype(np.float32))

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        """Pass text_sim_only flag to workers."""
        return {'text_sim_only': getattr(args, 'text_sim_only', False)}


if __name__ == '__main__':
    run_generator(DINOtxtGenerator)
