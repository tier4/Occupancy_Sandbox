#!/usr/bin/env python
"""Visualize DA3 vs Metric3D depth comparison on nuScenes images."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image
import os
import os.path as osp
from pathlib import Path
import argparse


def compute_depth_stats(depth1, depth2, max_depth=80):
    """Compute comparison statistics between two depth maps."""
    # Mask out very far depths
    valid_mask = (depth1 < max_depth) & (depth2 < max_depth) & (depth1 > 0) & (depth2 > 0)

    if valid_mask.sum() == 0:
        return {}

    depth1_valid = depth1[valid_mask]
    depth2_valid = depth2[valid_mask]

    # Absolute difference
    abs_diff = np.abs(depth1_valid - depth2_valid)

    # Relative difference
    rel_diff = abs_diff / (depth2_valid + 1e-6)

    stats = {
        'mae': abs_diff.mean(),
        'rmse': np.sqrt((abs_diff ** 2).mean()),
        'median_ae': np.median(abs_diff),
        'mean_rel_err': rel_diff.mean() * 100,  # percentage
        'valid_pixels': valid_mask.sum(),
        'total_pixels': depth1.size,
    }

    return stats


def create_depth_colormap(depth, vmin=0, vmax=80, colormap='turbo'):
    """Convert depth map to colored visualization."""
    # Clip depth values
    depth_clipped = np.clip(depth, vmin, vmax)

    # Normalize to [0, 1]
    depth_norm = (depth_clipped - vmin) / (vmax - vmin + 1e-6)

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    depth_colored = cmap(depth_norm)

    # Convert to uint8
    depth_colored = (depth_colored[:, :, :3] * 255).astype(np.uint8)

    return depth_colored


def create_difference_map(depth1, depth2, max_diff=10):
    """Create a difference map showing depth disagreement.

    Args:
        depth1: DA3 depth
        depth2: Metric3D depth (reference)
        max_diff: Maximum difference for color scaling

    Returns:
        RGB image where color indicates magnitude and direction of difference
    """
    diff = depth1 - depth2

    # Normalize to [-1, 1]
    diff_norm = np.clip(diff / max_diff, -1, 1)

    # Create RGB channels
    # Red: DA3 predicts deeper (positive difference)
    # Blue: DA3 predicts shallower (negative difference)
    # Green: Agreement
    h, w = diff.shape
    diff_map = np.zeros((h, w, 3), dtype=np.uint8)

    # DA3 deeper than Metric3D (red)
    positive_mask = diff_norm > 0.05
    diff_map[positive_mask, 0] = (diff_norm[positive_mask] * 255).astype(np.uint8)

    # DA3 shallower than Metric3D (blue)
    negative_mask = diff_norm < -0.05
    diff_map[negative_mask, 2] = (-diff_norm[negative_mask] * 255).astype(np.uint8)

    # Agreement (green)
    agreement_mask = (diff_norm >= -0.05) & (diff_norm <= 0.05)
    diff_map[agreement_mask, 1] = 255

    return diff_map


def visualize_comparison(da3_depth_path, metric3d_depth_path, img_path,
                        save_path=None, max_depth=80, resize_h=800):
    """Visualize DA3 vs Metric3D depth comparison.

    Args:
        da3_depth_path: Path to DA3 .npy depth file
        metric3d_depth_path: Path to Metric3D .npy depth file
        img_path: Path to corresponding RGB image
        save_path: Path to save visualization (if None, just display)
        max_depth: Maximum depth for visualization (meters)
        resize_h: Height to resize for visualization (maintains aspect ratio)
    """
    # Load depths and image
    da3_depth = np.load(da3_depth_path)
    metric3d_depth = np.load(metric3d_depth_path)
    img = np.array(Image.open(img_path))

    # Resize for visualization
    orig_h, orig_w = da3_depth.shape
    resize_w = int(orig_w * resize_h / orig_h)

    img_resized = np.array(Image.fromarray(img).resize((resize_w, resize_h), Image.BILINEAR))
    da3_resized = np.array(Image.fromarray(da3_depth).resize((resize_w, resize_h), Image.BILINEAR))
    metric3d_resized = np.array(Image.fromarray(metric3d_depth).resize((resize_w, resize_h), Image.BILINEAR))

    # Create colored depth maps
    da3_colored = create_depth_colormap(da3_resized, vmin=0, vmax=max_depth, colormap='turbo')
    metric3d_colored = create_depth_colormap(metric3d_resized, vmin=0, vmax=max_depth, colormap='turbo')

    # Create difference map
    diff_map = create_difference_map(da3_resized, metric3d_resized, max_diff=10)

    # Compute statistics
    stats = compute_depth_stats(da3_depth, metric3d_depth, max_depth=max_depth)

    # Create figure with 2 rows, 3 columns
    fig = plt.figure(figsize=(24, 14))

    # Row 1: Original, DA3 Depth, Metric3D Depth
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(img_resized)
    ax1.set_title('Original Image', fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = plt.subplot(2, 3, 2)
    im2 = ax2.imshow(da3_colored)
    ax2.set_title('DA3 Depth (Multiview)', fontsize=14, fontweight='bold', color='blue')
    ax2.axis('off')

    ax3 = plt.subplot(2, 3, 3)
    im3 = ax3.imshow(metric3d_colored)
    ax3.set_title('Metric3D Depth (Reference)', fontsize=14, fontweight='bold', color='green')
    ax3.axis('off')

    # Row 2: Overlays and Difference
    # DA3 overlay
    ax4 = plt.subplot(2, 3, 4)
    ax4.imshow(img_resized)
    ax4.imshow(da3_colored, alpha=0.5)
    ax4.set_title('DA3 Overlay (α=0.5)', fontsize=14, fontweight='bold', color='blue')
    ax4.axis('off')

    # Metric3D overlay
    ax5 = plt.subplot(2, 3, 5)
    ax5.imshow(img_resized)
    ax5.imshow(metric3d_colored, alpha=0.5)
    ax5.set_title('Metric3D Overlay (α=0.5)', fontsize=14, fontweight='bold', color='green')
    ax5.axis('off')

    # Difference map
    ax6 = plt.subplot(2, 3, 6)
    ax6.imshow(diff_map)
    ax6.set_title('Difference Map (DA3 - Metric3D)', fontsize=14, fontweight='bold')
    ax6.axis('off')

    # Adjust layout
    plt.tight_layout(rect=[0, 0.18, 1, 0.98])

    # Statistics text
    if stats:
        stats_text = (
            f"Image: {osp.basename(img_path)} | Resolution: {orig_h}×{orig_w} (display: {resize_h}×{resize_w})\n"
            f"DA3: Range=[{da3_depth.min():.1f}, {da3_depth.max():.1f}]m, Mean={da3_depth.mean():.1f}m | "
            f"Metric3D: Range=[{metric3d_depth.min():.1f}, {metric3d_depth.max():.1f}]m, Mean={metric3d_depth.mean():.1f}m\n"
            f"Comparison (valid pixels: {stats['valid_pixels']:,}/{stats['total_pixels']:,}): "
            f"MAE={stats['mae']:.2f}m | RMSE={stats['rmse']:.2f}m | "
            f"Median AE={stats['median_ae']:.2f}m | Mean Rel Err={stats['mean_rel_err']:.1f}%"
        )
    else:
        stats_text = f"Image: {osp.basename(img_path)} | Resolution: {orig_h}×{orig_w}"

    fig.text(0.5, 0.14, stats_text, ha='center', fontsize=11, style='italic', color='#333333',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    # Add colorbar
    cbar_ax = fig.add_axes([0.15, 0.08, 0.3, 0.02])
    sm = cm.ScalarMappable(cmap='turbo', norm=plt.Normalize(vmin=0, vmax=max_depth))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Depth (meters)', fontsize=10)

    # Add difference map legend
    legend_text = (
        "Difference Map Legend:\n"
        "🔴 Red: DA3 predicts deeper | 🔵 Blue: DA3 predicts shallower | 🟢 Green: Agreement (±0.5m)"
    )
    fig.text(0.65, 0.08, legend_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison to {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize DA3 vs Metric3D depth comparison')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to nuScenes image (required unless using --num_random)')
    parser.add_argument('--da3_dir', type=str, default='data/nuscenes_da3',
                       help='Directory containing DA3 depth maps')
    parser.add_argument('--metric3d_dir', type=str, default='data/nuscenes_metric3d',
                       help='Directory containing Metric3D depth maps')
    parser.add_argument('--output_dir', type=str, default='visualizations/depth_comparison',
                       help='Output directory for visualizations')
    parser.add_argument('--max_depth', type=float, default=80,
                       help='Maximum depth for visualization (meters)')
    parser.add_argument('--resize_h', type=int, default=800,
                       help='Height to resize for visualization')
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
        da3_files = sorted([f for f in os.listdir(args.da3_dir) if f.endswith('.npy')])

        # Filter to only files that exist in both directories
        common_files = []
        for fname in da3_files:
            metric3d_path = osp.join(args.metric3d_dir, fname)
            if osp.exists(metric3d_path):
                common_files.append(fname)

        print(f"Found {len(common_files)} images with both DA3 and Metric3D depth maps")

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

            da3_depth_path = osp.join(args.da3_dir, fname)
            metric3d_depth_path = osp.join(args.metric3d_dir, fname)
            save_path = output_dir / f"comparison_{i:03d}_{base_name}.png"

            print(f"[{i}/{len(selected)}] Processing {base_name}...")
            visualize_comparison(da3_depth_path, metric3d_depth_path, img_path,
                               save_path, args.max_depth, args.resize_h)

    else:
        # Single image mode
        img_path = args.image
        base_name = Path(img_path).stem

        da3_depth_path = osp.join(args.da3_dir, base_name + '.npy')
        metric3d_depth_path = osp.join(args.metric3d_dir, base_name + '.npy')

        if not osp.exists(da3_depth_path):
            print(f"Error: DA3 depth not found at {da3_depth_path}")
            return

        if not osp.exists(metric3d_depth_path):
            print(f"Error: Metric3D depth not found at {metric3d_depth_path}")
            return

        save_path = output_dir / f"comparison_{base_name}.png"
        visualize_comparison(da3_depth_path, metric3d_depth_path, img_path,
                           save_path, args.max_depth, args.resize_h)

    print(f"\nDone! Visualizations saved to {output_dir}/")


if __name__ == '__main__':
    main()
