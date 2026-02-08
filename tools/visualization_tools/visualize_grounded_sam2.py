#!/usr/bin/env python
"""Visualize Grounded SAM2 segmentation results."""
import os
import os.path as osp
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import SAM3_CLASSES as CLASS_NAMES, SAM3_COLORS as COLORS


def visualize_mask(mask_path, img_path, save_path=None, alpha=0.5):
    """Visualize segmentation mask overlaid on RGB image.

    Args:
        mask_path: Path to .npy mask file
        img_path: Path to corresponding RGB image
        save_path: Path to save visualization (if None, just display)
        alpha: Transparency of overlay (0=transparent, 1=opaque)
    """
    # Load mask and image
    mask = np.load(mask_path)
    img = np.array(Image.open(img_path))

    # Create colored mask
    colored_mask = COLORS[mask]

    # Create overlay
    overlay = (img * (1 - alpha) + colored_mask * alpha).astype(np.uint8)

    # Create figure with 3 subplots and extra space for legend
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    # Original image
    axes[0].imshow(img)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Segmentation mask
    axes[1].imshow(colored_mask)
    axes[1].set_title('Segmentation Mask', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(overlay)
    axes[2].set_title(f'Overlay (alpha={alpha})', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    # Adjust layout first
    plt.tight_layout(rect=[0, 0.15, 1, 0.98])

    # Calculate statistics
    total_pixels = mask.size
    unique_classes = np.unique(mask)
    class_stats = []
    for cls_id in unique_classes:
        count = np.sum(mask == cls_id)
        percentage = count / total_pixels * 100
        class_stats.append((cls_id, CLASS_NAMES[cls_id], percentage))

    # Add legend with better positioning
    legend_elements = []
    for cls_id, cls_name, percentage in class_stats:
        if cls_id > 0:  # Skip background
            color = COLORS[cls_id] / 255.0
            legend_elements.append(plt.Rectangle((0, 0), 1, 1, fc=color,
                                                label=f'{cls_name} ({percentage:.1f}%)'))

    if legend_elements:
        fig.legend(handles=legend_elements,
                  loc='lower center',
                  ncol=min(len(legend_elements), 6),
                  fontsize=11,
                  frameon=True,
                  fancybox=True,
                  shadow=True,
                  bbox_to_anchor=(0.5, 0.02))

    # Add statistics text above legend
    stats_text = f"Image: {osp.basename(img_path)} | Resolution: {mask.shape[0]}×{mask.shape[1]} | Classes: {len(unique_classes)}"
    fig.text(0.5, 0.10, stats_text, ha='center', fontsize=10, style='italic', color='#333333')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()

    plt.close()

    # Print detailed statistics
    print(f"\n=== Segmentation Statistics ===")
    print(f"Image: {osp.basename(img_path)}")
    print(f"Mask shape: {mask.shape}")
    print(f"Unique classes: {len(unique_classes)}")
    print(f"\nClass breakdown:")
    for cls_id in unique_classes:
        count = np.sum(mask == cls_id)
        percentage = count / total_pixels * 100
        print(f"  {cls_id:2d} {CLASS_NAMES[cls_id]:15s}: {count:7d} pixels ({percentage:5.2f}%)")
    print()


def find_image_path(mask_filename, img_base_path='data/nuscenes/samples'):
    """Find the corresponding image path for a mask file."""
    # Extract camera view from filename
    # Format: n008-2018-05-21-11-06-59-0400__CAM_BACK__1526915298887570.npy
    parts = mask_filename.replace('.npy', '').split('__')
    if len(parts) >= 2:
        camera_view = parts[1]  # e.g., CAM_BACK
        scene_and_timestamp = '__'.join(parts)

        # Try to find image
        image_path = osp.join(img_base_path, camera_view, scene_and_timestamp + '.jpg')
        if not osp.exists(image_path):
            # Try .png
            image_path = osp.join(img_base_path, camera_view, scene_and_timestamp + '.png')

        if osp.exists(image_path):
            return image_path

    return None


def main():
    parser = argparse.ArgumentParser(description='Visualize Grounded SAM2 segmentation results')
    parser.add_argument('--mask', type=str, help='Path to .npy mask file')
    parser.add_argument('--image', type=str, help='Path to RGB image (optional, will auto-detect)')
    parser.add_argument('--output', type=str, help='Path to save visualization')
    parser.add_argument('--alpha', type=float, default=0.5, help='Overlay transparency (0-1)')
    parser.add_argument('--mask_dir', type=str, default='nuscenes_grounded_sam2',
                       help='Directory containing mask files')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of random samples to visualize')
    args = parser.parse_args()

    if args.mask:
        # Visualize specific mask
        image_path = args.image
        if not image_path:
            image_path = find_image_path(osp.basename(args.mask))
            if not image_path:
                print(f"Error: Could not find image for mask {args.mask}")
                return

        visualize_mask(args.mask, image_path, args.output, args.alpha)

    else:
        # Visualize random samples
        mask_files = list(Path(args.mask_dir).glob('*.npy'))
        if not mask_files:
            print(f"No mask files found in {args.mask_dir}")
            return

        print(f"Found {len(mask_files)} mask files")

        # Sample random masks
        num_samples = min(args.num_samples, len(mask_files))
        sample_indices = np.random.choice(len(mask_files), num_samples, replace=False)

        output_dir = Path('visualizations/grounded_sam2')
        output_dir.mkdir(parents=True, exist_ok=True)

        for i, idx in enumerate(sample_indices):
            mask_path = mask_files[idx]
            image_path = find_image_path(mask_path.name)

            if not image_path:
                print(f"Skipping {mask_path.name}: image not found")
                continue

            output_path = output_dir / f"sample_{i+1}_{mask_path.stem}.png"
            print(f"\n[{i+1}/{num_samples}] Processing {mask_path.name}")
            visualize_mask(str(mask_path), image_path, str(output_path), args.alpha)


if __name__ == '__main__':
    main()
