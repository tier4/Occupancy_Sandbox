#!/usr/bin/env python
"""
Text prototype embedding generator.

Generates normalized text embeddings for OCC3D semantic classes using DINOtxt.
These embeddings serve as supervision targets for the semantic segmentation head.

Output: torch tensor of shape (num_classes, embed_dim) saved as .pth file.
"""

import os
import sys
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

# Add DINOv3 to path
sys.path.insert(0, '/mnt/nvme3/dinov3-server/dinov3')
os.environ['TORCH_HOME'] = '/mnt/nvme3/dinov3-server/models/'

# 21 fine-grained text prompts for open-vocabulary segmentation.
# Canonical source: tools/constants.py :: TEXT_PROMPTS_21
OCC3D_PROMPTS_21 = [
    "barrier", "bicycle", "bus", "car", "construction vehicle",
    "motorcycle", "person", "cone", "trailer", "truck",
    "road", "sidewalk", "terrain", "grass",
    "building", "wall", "fence", "pole", "sign",
    "vegetation", "sky",
]

# Original 17 direct classes
OCC3D_CLASSES_17 = [
    "car", "truck", "construction vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic cone",
    "driveable surface", "other flat surface", "sidewalk", "terrain",
    "manmade structure", "vegetation", "other objects"
]


class TextPrototypeGenerator:
    """Generate text prototype embeddings using DINOtxt."""

    def __init__(self):
        self.name = 'TextPrototypes'
        self.default_output_path = 'ckpts/text_proto_embeds_dinotxt_21.pth'

    def generate(
        self,
        output_path: str = None,
        device: str = 'cuda:0',
        use_21_prompts: bool = True
    ) -> torch.Tensor:
        """
        Generate normalized text embeddings for OCC3D semantic classes.

        Args:
            output_path: Where to save the text prototypes
            device: Device to use for computation
            use_21_prompts: Use 21 prompts (True) or 17 direct classes (False)

        Returns:
            Normalized text embeddings tensor
        """
        from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l

        if output_path is None:
            output_path = self.default_output_path

        print(f"Loading DINOtxt model on {device}...")
        model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=True)
        model = model.to(device).eval()

        # Choose prompt set
        class_names = OCC3D_PROMPTS_21 if use_21_prompts else OCC3D_CLASSES_17
        print(f"\nGenerating text prototypes for {len(class_names)} classes...")

        with torch.no_grad():
            tokenized = tokenizer.tokenize(class_names).to(device)
            text_features = model.encode_text(tokenized)  # [num_classes, 2048]

            # Extract patch-aligned portion (second half)
            text_aligned = text_features[:, 1024:]  # [num_classes, 1024]

            # Normalize for cosine similarity
            text_normalized = F.normalize(text_aligned, p=2, dim=1)

        # Save prototypes
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torch.save(text_normalized, output_path)

        print(f"\nText prototypes generated")
        print(f"  Shape: {text_normalized.shape}")
        print(f"  Dtype: {text_normalized.dtype}")
        print(f"  Saved to: {output_path}")

        # Print sample embeddings
        print(f"\nSample embeddings (first 5 classes):")
        for i in range(min(5, len(class_names))):
            norm = torch.norm(text_normalized[i]).item()
            print(f"  {class_names[i]:25s} - L2 norm: {norm:.6f}")

        return text_normalized

    def run(
        self,
        output_path: str = None,
        device: str = 'cuda:0',
        use_21_prompts: bool = True
    ) -> None:
        """Run the generator (for CLI compatibility)."""
        self.generate(output_path, device, use_21_prompts)


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate DINOtxt text prototype embeddings')
    parser.add_argument('--output', type=str, default='ckpts/text_proto_embeds_dinotxt_21.pth',
                        help='Output path for text prototypes')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    parser.add_argument('--use-17-prompts', action='store_true',
                        help='Use 17 direct class prompts instead of 21')
    args = parser.parse_args()

    generator = TextPrototypeGenerator()
    generator.run(args.output, args.device, use_21_prompts=not args.use_17_prompts)


if __name__ == '__main__':
    main()
