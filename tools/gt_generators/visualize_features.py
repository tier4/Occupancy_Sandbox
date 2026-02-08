#!/usr/bin/env python
"""
Visualize and compare feature extractors (FeatUp, DINOv3CLIP, etc.)

Usage:
    python visualize_features.py --image_name n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404
    python visualize_features.py --num_samples 5 --output_dir /path/to/output
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
from sklearn.decomposition import PCA

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import SAM3_CLASSES as CLASSES, SAM3_COLORS

COLORS = SAM3_COLORS.tolist()
CMAP = ListedColormap(np.array(COLORS) / 255.0)


def pca_rgb(features: np.ndarray) -> np.ndarray:
    """Convert features to RGB using PCA (first 3 components)."""
    C, H, W = features.shape
    feat_flat = features.reshape(C, -1).T  # (H*W, C)
    pca = PCA(n_components=3)
    rgb = pca.fit_transform(feat_flat)  # (H*W, 3)
    # Normalize to [0, 1]
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    return rgb.reshape(H, W, 3)


def compute_semantic(features: np.ndarray, text_embeds: torch.Tensor, normalize: bool = True):
    """Compute semantic predictions from features and text embeddings."""
    feat_t = torch.from_numpy(features).float()
    if normalize:
        feat_t = F.normalize(feat_t, dim=0)

    # Compute similarity: (C, H, W) @ (C, N) -> (H, W, N)
    sim = torch.einsum('chw,cn->hwn', feat_t, text_embeds)
    pred = sim.argmax(dim=-1).numpy()
    max_prob = torch.softmax(sim, dim=-1).max(dim=-1)[0].mean().item()

    return pred, max_prob, sim


def visualize_comparison(
    img_path: str,
    features_dict: dict,
    text_embeds_dict: dict,
    output_path: str,
    normalize_dict: dict = None
):
    """
    Create comparison visualization for multiple feature types.

    Args:
        img_path: Path to original image
        features_dict: Dict of {name: features_array}
        text_embeds_dict: Dict of {name: text_embeddings}
        output_path: Path to save visualization
        normalize_dict: Dict of {name: bool} for whether to L2-normalize features
    """
    if normalize_dict is None:
        normalize_dict = {k: True for k in features_dict}

    num_features = len(features_dict)
    fig, axes = plt.subplots(3, num_features + 1, figsize=(5 * (num_features + 1), 12))

    # Row labels
    row_labels = ['', 'PCA\nVisualization', 'Semantic\nPredictions']

    # Original image (first column)
    img = Image.open(img_path)
    cam = Path(img_path).parent.name

    axes[0, 0].imshow(img)
    axes[0, 0].set_title(f'Original Image\n{cam}', fontsize=11)
    axes[0, 0].axis('off')

    for row in range(1, 3):
        axes[row, 0].axis('off')
        axes[row, 0].text(0.5, 0.5, row_labels[row], ha='center', va='center',
                          fontsize=14, transform=axes[row, 0].transAxes)

    # Process each feature type
    for col, (name, features) in enumerate(features_dict.items(), start=1):
        text_embeds = text_embeds_dict[name]
        normalize = normalize_dict.get(name, True)

        # Row 1: L2 Norm
        l2_norm = np.linalg.norm(features, axis=0)
        im = axes[0, col].imshow(l2_norm, cmap='viridis')
        axes[0, col].set_title(f'{name} L2 Norm\n{l2_norm.mean():.2f} ± {l2_norm.std():.2f}', fontsize=11)
        axes[0, col].axis('off')
        plt.colorbar(im, ax=axes[0, col], fraction=0.046)

        # Row 2: PCA
        pca_vis = pca_rgb(features)
        axes[1, col].imshow(pca_vis)
        axes[1, col].set_title(f'{name} PCA (RGB)', fontsize=11)
        axes[1, col].axis('off')

        # Row 3: Semantic predictions
        pred, max_prob, sim = compute_semantic(features, text_embeds, normalize=normalize)
        axes[2, col].imshow(pred, cmap=CMAP, vmin=0, vmax=17)
        axes[2, col].set_title(f'{name}→Text\nmax_prob={max_prob:.3f}\nsim=[{sim.min():.2f}, {sim.max():.2f}]', fontsize=11)
        axes[2, col].axis('off')

    # Add legend
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor=np.array(COLORS[i]) / 255.0, label=f'{i}: {CLASSES[i]}')
        for i in range(18)
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.10)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize feature comparisons')
    parser.add_argument('--image_name', type=str, help='Specific image name to visualize')
    parser.add_argument('--num_samples', type=int, default=3, help='Number of random samples')
    parser.add_argument('--output_dir', type=str,
                        default='/mnt/nvme0/Occupancy_Sandbox/visualizations',
                        help='Output directory for visualizations')
    parser.add_argument('--featup_dir', type=str,
                        default='/mnt/nvme0/data/nuscenes_featup',
                        help='FeatUp features directory')
    parser.add_argument('--dinov3clip_dir', type=str,
                        default='/tmp/test_dinov3clip_seg',
                        help='DINOv3CLIP features directory')
    parser.add_argument('--nuscenes_dir', type=str,
                        default='/mnt/nvme0/data/nuscenes/samples',
                        help='nuScenes samples directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load text embeddings
    text_embeds = {
        'FeatUp': torch.load('/mnt/nvme0/GaussTR/ckpts/text_proto_embeds_clip.pth',
                             map_location='cpu')[:, :18],
        'DINOv3CLIP': torch.load('/mnt/nvme0/GaussTR/ckpts/text_proto_embeds_dinov3clip.pth',
                                  map_location='cpu'),
    }

    # Find common images
    featup_files = set(f.replace('.npy', '') for f in os.listdir(args.featup_dir) if f.endswith('.npy'))
    dinov3_files = set(f.replace('.npy', '') for f in os.listdir(args.dinov3clip_dir) if f.endswith('.npy'))
    common = list(featup_files & dinov3_files)

    if args.image_name:
        images = [args.image_name] if args.image_name in common else []
    else:
        images = common[:args.num_samples]

    print(f"Processing {len(images)} images...")

    for img_name in images:
        cam = img_name.split('__')[1]
        img_path = f"{args.nuscenes_dir}/{cam}/{img_name}.jpg"

        if not os.path.exists(img_path):
            print(f"Skip (image not found): {img_name}")
            continue

        # Load features
        features = {
            'FeatUp': np.load(f"{args.featup_dir}/{img_name}.npy"),
            'DINOv3CLIP': np.load(f"{args.dinov3clip_dir}/{img_name}.npy"),
        }

        # Normalize settings (FeatUp needs normalization, DINOv3CLIP is pre-normalized)
        normalize = {
            'FeatUp': True,
            'DINOv3CLIP': False,
        }

        output_path = f"{args.output_dir}/comparison_{cam.lower()}_{img_name[-10:]}.png"

        visualize_comparison(
            img_path=img_path,
            features_dict=features,
            text_embeds_dict=text_embeds,
            output_path=output_path,
            normalize_dict=normalize
        )


if __name__ == '__main__':
    main()
