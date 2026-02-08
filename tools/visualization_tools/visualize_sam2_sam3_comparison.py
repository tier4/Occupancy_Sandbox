#!/usr/bin/env python
"""Visualize SAM 2 vs SAM 3 comparison on nuScenes images."""
import os
import os.path as osp
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import SAM3_CLASSES as CLASS_NAMES, SAM3_COLORS as COLORS


def compute_iou(mask1, mask2):
    """Compute IoU between two masks."""
    intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
    union = np.logical_or(mask1 > 0, mask2 > 0).sum()
    if union == 0:
        return 0.0
    return intersection / union


def create_difference_map(mask1, mask2):
    """Create a difference map showing agreement/disagreement.

    Returns:
        RGB image where:
        - White: Both agree (both background or both same class)
        - Green: SAM 3 labeled, SAM 2 background
        - Red: SAM 2 labeled, SAM 3 background
        - Yellow: Both labeled but different classes
    """
    h, w = mask1.shape
    diff_map = np.ones((h, w, 3), dtype=np.uint8) * 255  # Start with white

    # SAM 3 has label, SAM 2 doesn't
    sam3_only = (mask1 == 0) & (mask2 > 0)
    diff_map[sam3_only] = [0, 255, 0]  # Green

    # SAM 2 has label, SAM 3 doesn't
    sam2_only = (mask1 > 0) & (mask2 == 0)
    diff_map[sam2_only] = [255, 0, 0]  # Red

    # Both labeled but different classes
    different = (mask1 > 0) & (mask2 > 0) & (mask1 != mask2)
    diff_map[different] = [255, 255, 0]  # Yellow

    return diff_map


def visualize_comparison(sam2_mask_path, sam3_mask_path, img_path, save_path=None, alpha=0.5):
    """Visualize SAM 2 vs SAM 3 comparison.

    Args:
        sam2_mask_path: Path to SAM 2 .npy mask file
        sam3_mask_path: Path to SAM 3 .npy mask file
        img_path: Path to corresponding RGB image
        save_path: Path to save visualization (if None, just display)
        alpha: Transparency of overlay (0=transparent, 1=opaque)
    """
    # Load masks and image
    sam2_mask = np.load(sam2_mask_path)
    sam3_mask = np.load(sam3_mask_path)
    img = np.array(Image.open(img_path))

    # Create colored masks
    sam2_colored = COLORS[sam2_mask]
    sam3_colored = COLORS[sam3_mask]

    # Create overlays
    sam2_overlay = (img * (1 - alpha) + sam2_colored * alpha).astype(np.uint8)
    sam3_overlay = (img * (1 - alpha) + sam3_colored * alpha).astype(np.uint8)

    # Create difference map
    diff_map = create_difference_map(sam2_mask, sam3_mask)

    # Create figure with 2 rows, 3 columns
    fig = plt.figure(figsize=(24, 14))

    # Row 1: Original, SAM 2 Mask, SAM 3 Mask
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(img)
    ax1.set_title('Original Image', fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = plt.subplot(2, 3, 2)
    ax2.imshow(sam2_colored)
    ax2.set_title('SAM 2 Segmentation', fontsize=14, fontweight='bold', color='blue')
    ax2.axis('off')

    ax3 = plt.subplot(2, 3, 3)
    ax3.imshow(sam3_colored)
    ax3.set_title('SAM 3 Segmentation', fontsize=14, fontweight='bold', color='green')
    ax3.axis('off')

    # Row 2: SAM 2 Overlay, SAM 3 Overlay, Difference Map
    ax4 = plt.subplot(2, 3, 4)
    ax4.imshow(sam2_overlay)
    ax4.set_title(f'SAM 2 Overlay (α={alpha})', fontsize=14, fontweight='bold', color='blue')
    ax4.axis('off')

    ax5 = plt.subplot(2, 3, 5)
    ax5.imshow(sam3_overlay)
    ax5.set_title(f'SAM 3 Overlay (α={alpha})', fontsize=14, fontweight='bold', color='green')
    ax5.axis('off')

    ax6 = plt.subplot(2, 3, 6)
    ax6.imshow(diff_map)
    ax6.set_title('Difference Map', fontsize=14, fontweight='bold')
    ax6.axis('off')

    # Adjust layout to make room for legend and stats
    plt.tight_layout(rect=[0, 0.20, 1, 0.98])

    # Calculate statistics
    total_pixels = sam2_mask.size

    # SAM 2 stats
    sam2_classes = np.unique(sam2_mask)
    sam2_coverage = (sam2_mask > 0).sum() / total_pixels * 100
    sam2_class_count = len(sam2_classes) - 1  # Exclude background

    # SAM 3 stats
    sam3_classes = np.unique(sam3_mask)
    sam3_coverage = (sam3_mask > 0).sum() / total_pixels * 100
    sam3_class_count = len(sam3_classes) - 1  # Exclude background

    # IoU
    iou = compute_iou(sam2_mask, sam3_mask)

    # Difference stats
    agreement = np.sum((sam2_mask > 0) & (sam3_mask > 0) & (sam2_mask == sam3_mask)) / total_pixels * 100
    sam3_only = np.sum((sam2_mask == 0) & (sam3_mask > 0)) / total_pixels * 100
    sam2_only = np.sum((sam2_mask > 0) & (sam3_mask == 0)) / total_pixels * 100
    different = np.sum((sam2_mask > 0) & (sam3_mask > 0) & (sam2_mask != sam3_mask)) / total_pixels * 100

    # Statistics text
    stats_text = (
        f"Image: {osp.basename(img_path)} | Resolution: {sam2_mask.shape[0]}×{sam2_mask.shape[1]}\n"
        f"SAM 2: Coverage={sam2_coverage:.1f}% | Classes={sam2_class_count}/17 | "
        f"SAM 3: Coverage={sam3_coverage:.1f}% | Classes={sam3_class_count}/17 | "
        f"IoU={iou:.3f}\n"
        f"Difference: Agreement={agreement:.1f}% | SAM3 Only={sam3_only:.1f}% | SAM2 Only={sam2_only:.1f}% | Different Class={different:.1f}%"
    )
    fig.text(0.5, 0.16, stats_text, ha='center', fontsize=11, style='italic', color='#333333',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    # Create legend with only classes present in either mask
    all_classes = sorted(set(sam2_classes) | set(sam3_classes))
    all_classes = [c for c in all_classes if c > 0]  # Exclude background

    legend_elements = []
    for cls_id in all_classes:
        cls_name = CLASS_NAMES[cls_id]
        color = COLORS[cls_id] / 255.0

        # Calculate percentages
        sam2_pct = np.sum(sam2_mask == cls_id) / total_pixels * 100
        sam3_pct = np.sum(sam3_mask == cls_id) / total_pixels * 100

        # Mark which model detected it
        markers = []
        if sam2_pct > 0:
            markers.append('S2')
        if sam3_pct > 0:
            markers.append('S3')
        marker_str = ','.join(markers)

        legend_elements.append(
            Rectangle((0, 0), 1, 1, fc=color,
                     label=f'{cls_name}: S2={sam2_pct:.1f}%, S3={sam3_pct:.1f}% [{marker_str}]')
        )

    # Add difference map legend
    legend_elements.extend([
        Rectangle((0, 0), 1, 1, fc=[0, 1, 0], label='Green: SAM 3 Only'),
        Rectangle((0, 0), 1, 1, fc=[1, 0, 0], label='Red: SAM 2 Only'),
        Rectangle((0, 0), 1, 1, fc=[1, 1, 0], label='Yellow: Different Class'),
        Rectangle((0, 0), 1, 1, fc=[1, 1, 1], label='White: Agreement'),
    ])

    # Position legend at bottom
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(6, len(legend_elements)),
        fontsize=9,
        framealpha=0.95,
        shadow=True,
        title='Class Distribution & Difference Legend',
        title_fontsize=10
    )

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison to {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize SAM 2 vs SAM 3 comparison')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to nuScenes image (required unless using --num_random)')
    parser.add_argument('--sam2_mask_dir', type=str, default='nuscenes_grounded_sam2',
                       help='Directory containing SAM 2 masks')
    parser.add_argument('--sam3_mask_dir', type=str, default='nuscenes_sam3',
                       help='Directory containing SAM 3 masks')
    parser.add_argument('--output_dir', type=str, default='visualizations/sam2_sam3_comparison',
                       help='Output directory for visualizations')
    parser.add_argument('--alpha', type=float, default=0.5,
                       help='Overlay transparency (0=transparent, 1=opaque)')
    parser.add_argument('--num_random', type=int, default=None,
                       help='Generate visualizations for N random images')
    args = parser.parse_args()

    # Validate arguments
    if args.num_random is None and args.image is None:
        parser.error("Either --image or --num_random must be specified")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.num_random:
        # Generate for random images
        sam3_files = sorted([f for f in os.listdir(args.sam3_mask_dir) if f.endswith('.npy')])

        # Filter to only files that exist in both directories
        common_files = []
        for fname in sam3_files:
            sam2_path = osp.join(args.sam2_mask_dir, fname)
            if osp.exists(sam2_path):
                common_files.append(fname)

        print(f"Found {len(common_files)} images with both SAM 2 and SAM 3 masks")

        # Select random samples
        import random
        random.seed(42)
        selected = random.sample(common_files, min(args.num_random, len(common_files)))

        for i, fname in enumerate(selected, 1):
            # Find corresponding image
            base_name = fname.replace('.npy', '')

            # Search for image in nuScenes directory structure
            img_path = None
            for view_dir in os.listdir('data/nuscenes/samples'):
                candidate = osp.join('data/nuscenes/samples', view_dir, base_name + '.jpg')
                if osp.exists(candidate):
                    img_path = candidate
                    break

            if img_path is None:
                print(f"Skipping {fname}: image not found")
                continue

            sam2_mask_path = osp.join(args.sam2_mask_dir, fname)
            sam3_mask_path = osp.join(args.sam3_mask_dir, fname)
            save_path = output_dir / f"comparison_{i:03d}_{base_name}.png"

            print(f"[{i}/{len(selected)}] Processing {base_name}...")
            visualize_comparison(sam2_mask_path, sam3_mask_path, img_path, save_path, args.alpha)

    else:
        # Single image mode
        img_path = args.image
        base_name = Path(img_path).stem

        sam2_mask_path = osp.join(args.sam2_mask_dir, base_name + '.npy')
        sam3_mask_path = osp.join(args.sam3_mask_dir, base_name + '.npy')

        if not osp.exists(sam2_mask_path):
            print(f"Error: SAM 2 mask not found at {sam2_mask_path}")
            return

        if not osp.exists(sam3_mask_path):
            print(f"Error: SAM 3 mask not found at {sam3_mask_path}")
            return

        save_path = output_dir / f"comparison_{base_name}.png"
        visualize_comparison(sam2_mask_path, sam3_mask_path, img_path, save_path, args.alpha)

    print(f"\nDone! Visualizations saved to {output_dir}/")


if __name__ == '__main__':
    main()
