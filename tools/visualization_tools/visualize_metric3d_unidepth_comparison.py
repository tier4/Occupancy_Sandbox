#!/usr/bin/env python
"""Visualize Metric3D vs UniDepth depth comparison on nuScenes images."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image
import os
import os.path as osp
from pathlib import Path
import argparse


def compute_depth_stats(depth1, depth2, max_depth=80):
    """Compute comparison statistics between two depth maps.

    Args:
        depth1: First depth map (e.g., Metric3D)
        depth2: Second depth map (e.g., UniDepth)
        max_depth: Maximum valid depth in meters

    Returns:
        Dictionary of comparison statistics
    """
    # Mask out invalid depths
    valid_mask = (depth1 < max_depth) & (depth2 < max_depth) & (depth1 > 0) & (depth2 > 0)

    if valid_mask.sum() == 0:
        return {}

    depth1_valid = depth1[valid_mask]
    depth2_valid = depth2[valid_mask]

    # Absolute difference
    abs_diff = np.abs(depth1_valid - depth2_valid)

    # Relative difference (using mean as reference)
    mean_depth = (depth1_valid + depth2_valid) / 2
    rel_diff = abs_diff / (mean_depth + 1e-6)

    # Correlation
    correlation = np.corrcoef(depth1_valid, depth2_valid)[0, 1]

    # Depth-wise error analysis
    near_mask = mean_depth < 20
    mid_mask = (mean_depth >= 20) & (mean_depth < 50)
    far_mask = mean_depth >= 50

    stats = {
        'mae': abs_diff.mean(),
        'rmse': np.sqrt((abs_diff ** 2).mean()),
        'median_ae': np.median(abs_diff),
        'mean_rel_err': rel_diff.mean() * 100,
        'correlation': correlation,
        'valid_pixels': valid_mask.sum(),
        'total_pixels': depth1.size,
        'depth1_mean': depth1_valid.mean(),
        'depth2_mean': depth2_valid.mean(),
        'depth1_std': depth1_valid.std(),
        'depth2_std': depth2_valid.std(),
        'mae_near': abs_diff[near_mask].mean() if near_mask.sum() > 0 else np.nan,
        'mae_mid': abs_diff[mid_mask].mean() if mid_mask.sum() > 0 else np.nan,
        'mae_far': abs_diff[far_mask].mean() if far_mask.sum() > 0 else np.nan,
    }

    return stats


def create_depth_colormap(depth, vmin=0, vmax=80, colormap='turbo'):
    """Convert depth map to colored visualization."""
    depth_clipped = np.clip(depth, vmin, vmax)
    depth_norm = (depth_clipped - vmin) / (vmax - vmin + 1e-6)
    cmap = cm.get_cmap(colormap)
    depth_colored = cmap(depth_norm)
    depth_colored = (depth_colored[:, :, :3] * 255).astype(np.uint8)
    return depth_colored


def create_difference_map(depth1, depth2, max_diff=10):
    """Create a difference map showing depth disagreement.

    Args:
        depth1: Metric3D depth
        depth2: UniDepth depth (reference)
        max_diff: Maximum difference for color scaling

    Returns:
        RGB image where color indicates magnitude and direction of difference
    """
    diff = depth1 - depth2
    diff_norm = np.clip(diff / max_diff, -1, 1)

    h, w = diff.shape
    diff_map = np.zeros((h, w, 3), dtype=np.uint8)

    # Metric3D deeper than UniDepth (red)
    positive_mask = diff_norm > 0.05
    diff_map[positive_mask, 0] = (diff_norm[positive_mask] * 255).astype(np.uint8)

    # Metric3D shallower than UniDepth (blue)
    negative_mask = diff_norm < -0.05
    diff_map[negative_mask, 2] = (-diff_norm[negative_mask] * 255).astype(np.uint8)

    # Agreement (green)
    agreement_mask = (diff_norm >= -0.05) & (diff_norm <= 0.05)
    diff_map[agreement_mask, 1] = 255

    return diff_map


def visualize_comparison(metric3d_depth_path, unidepth_depth_path, img_path,
                        save_path=None, max_depth=80, resize_h=800):
    """Visualize Metric3D vs UniDepth depth comparison."""
    # Load depths and image
    metric3d_depth = np.load(metric3d_depth_path)
    unidepth_depth = np.load(unidepth_depth_path)
    img = np.array(Image.open(img_path))

    # Resize for visualization
    orig_h, orig_w = metric3d_depth.shape
    resize_w = int(orig_w * resize_h / orig_h)

    img_resized = np.array(Image.fromarray(img).resize((resize_w, resize_h), Image.BILINEAR))
    metric3d_resized = np.array(Image.fromarray(metric3d_depth).resize((resize_w, resize_h), Image.BILINEAR))
    unidepth_resized = np.array(Image.fromarray(unidepth_depth).resize((resize_w, resize_h), Image.BILINEAR))

    # Create colored depth maps
    metric3d_colored = create_depth_colormap(metric3d_resized, vmin=0, vmax=max_depth, colormap='turbo')
    unidepth_colored = create_depth_colormap(unidepth_resized, vmin=0, vmax=max_depth, colormap='turbo')

    # Create difference map
    diff_map = create_difference_map(metric3d_resized, unidepth_resized, max_diff=10)

    # Compute statistics
    stats = compute_depth_stats(metric3d_depth, unidepth_depth, max_depth=max_depth)

    # Create figure with 2 rows, 3 columns
    fig = plt.figure(figsize=(24, 14))

    # Row 1: Original, Metric3D Depth, UniDepth Depth
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(img_resized)
    ax1.set_title('Original Image', fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = plt.subplot(2, 3, 2)
    ax2.imshow(metric3d_colored)
    ax2.set_title('Metric3D Depth', fontsize=14, fontweight='bold', color='blue')
    ax2.axis('off')

    ax3 = plt.subplot(2, 3, 3)
    ax3.imshow(unidepth_colored)
    ax3.set_title('UniDepth Depth', fontsize=14, fontweight='bold', color='green')
    ax3.axis('off')

    # Row 2: Overlays and Difference
    ax4 = plt.subplot(2, 3, 4)
    ax4.imshow(img_resized)
    ax4.imshow(metric3d_colored, alpha=0.5)
    ax4.set_title('Metric3D Overlay', fontsize=14, fontweight='bold', color='blue')
    ax4.axis('off')

    ax5 = plt.subplot(2, 3, 5)
    ax5.imshow(img_resized)
    ax5.imshow(unidepth_colored, alpha=0.5)
    ax5.set_title('UniDepth Overlay', fontsize=14, fontweight='bold', color='green')
    ax5.axis('off')

    ax6 = plt.subplot(2, 3, 6)
    ax6.imshow(diff_map)
    ax6.set_title('Difference (Metric3D - UniDepth)', fontsize=14, fontweight='bold')
    ax6.axis('off')

    plt.tight_layout(rect=[0, 0.18, 1, 0.98])

    # Statistics text
    if stats:
        stats_text = (
            f"Image: {osp.basename(img_path)} | Resolution: {orig_h}x{orig_w}\n"
            f"Metric3D: Range=[{metric3d_depth.min():.1f}, {metric3d_depth.max():.1f}]m, "
            f"Mean={stats['depth1_mean']:.1f}m, Std={stats['depth1_std']:.1f}m\n"
            f"UniDepth: Range=[{unidepth_depth.min():.1f}, {unidepth_depth.max():.1f}]m, "
            f"Mean={stats['depth2_mean']:.1f}m, Std={stats['depth2_std']:.1f}m\n"
            f"Comparison: MAE={stats['mae']:.2f}m | RMSE={stats['rmse']:.2f}m | "
            f"Corr={stats['correlation']:.3f} | Rel Err={stats['mean_rel_err']:.1f}%\n"
            f"MAE by range: Near(<20m)={stats['mae_near']:.2f}m | Mid(20-50m)={stats['mae_mid']:.2f}m | Far(>50m)={stats['mae_far']:.2f}m"
        )
    else:
        stats_text = f"Image: {osp.basename(img_path)} | Resolution: {orig_h}x{orig_w}"

    fig.text(0.5, 0.12, stats_text, ha='center', fontsize=11, style='italic', color='#333333',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    # Add colorbar
    cbar_ax = fig.add_axes([0.15, 0.06, 0.3, 0.02])
    sm = cm.ScalarMappable(cmap='turbo', norm=plt.Normalize(vmin=0, vmax=max_depth))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Depth (meters)', fontsize=10)

    # Add difference map legend
    legend_text = (
        "Difference Map Legend:\n"
        "Red: Metric3D deeper | Blue: Metric3D shallower | Green: Agreement"
    )
    fig.text(0.65, 0.06, legend_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison to {save_path}")
    else:
        plt.show()

    plt.close()

    return stats


def compute_aggregate_stats(all_stats):
    """Compute aggregate statistics across all images."""
    keys = ['mae', 'rmse', 'median_ae', 'mean_rel_err', 'correlation',
            'mae_near', 'mae_mid', 'mae_far']

    agg = {}
    for key in keys:
        values = [s[key] for s in all_stats if key in s and not np.isnan(s.get(key, np.nan))]
        if values:
            agg[f'{key}_mean'] = np.mean(values)
            agg[f'{key}_std'] = np.std(values)
            agg[f'{key}_median'] = np.median(values)

    return agg


def main():
    parser = argparse.ArgumentParser(description='Visualize Metric3D vs UniDepth depth comparison')
    parser.add_argument('--metric3d_dir', type=str, default='/mnt/nvme0/data/nuscenes_metric3d',
                       help='Directory containing Metric3D depth maps')
    parser.add_argument('--unidepth_dir', type=str, default='/mnt/nvme0/data/nuscenes_unidepth',
                       help='Directory containing UniDepth depth maps')
    parser.add_argument('--image_dir', type=str, default='/mnt/nvme0/data/nuscenes/samples',
                       help='Directory containing nuScenes images')
    parser.add_argument('--output_dir', type=str, default='visualizations/metric3d_unidepth_comparison',
                       help='Output directory for visualizations')
    parser.add_argument('--max_depth', type=float, default=80,
                       help='Maximum depth for visualization (meters)')
    parser.add_argument('--resize_h', type=int, default=800,
                       help='Height to resize for visualization')
    parser.add_argument('--num_random', type=int, default=10,
                       help='Number of random images to compare')
    parser.add_argument('--stats_only', action='store_true',
                       help='Only compute statistics without generating visualizations')
    parser.add_argument('--num_stats', type=int, default=1000,
                       help='Number of images for statistics computation')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find common files
    metric3d_files = set(f for f in os.listdir(args.metric3d_dir) if f.endswith('.npy'))
    unidepth_files = set(f for f in os.listdir(args.unidepth_dir) if f.endswith('.npy'))
    common_files = sorted(metric3d_files & unidepth_files)

    print(f"Found {len(metric3d_files)} Metric3D files")
    print(f"Found {len(unidepth_files)} UniDepth files")
    print(f"Found {len(common_files)} common files")

    if args.stats_only:
        # Compute statistics over many images
        import random
        random.seed(42)
        selected = random.sample(common_files, min(args.num_stats, len(common_files)))

        all_stats = []
        for i, fname in enumerate(selected):
            metric3d_path = osp.join(args.metric3d_dir, fname)
            unidepth_path = osp.join(args.unidepth_dir, fname)

            metric3d_depth = np.load(metric3d_path)
            unidepth_depth = np.load(unidepth_path)

            stats = compute_depth_stats(metric3d_depth, unidepth_depth, max_depth=args.max_depth)
            if stats:
                all_stats.append(stats)

            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(selected)} images...")

        # Aggregate statistics
        agg = compute_aggregate_stats(all_stats)

        print("\n" + "=" * 60)
        print("AGGREGATE STATISTICS (Metric3D vs UniDepth)")
        print("=" * 60)
        print(f"Samples analyzed: {len(all_stats)}")
        print(f"\nOverall Metrics:")
        print(f"  MAE:         {agg['mae_mean']:.3f} +/- {agg['mae_std']:.3f} m (median: {agg['mae_median']:.3f})")
        print(f"  RMSE:        {agg['rmse_mean']:.3f} +/- {agg['rmse_std']:.3f} m (median: {agg['rmse_median']:.3f})")
        print(f"  Median AE:   {agg['median_ae_mean']:.3f} +/- {agg['median_ae_std']:.3f} m")
        print(f"  Rel Error:   {agg['mean_rel_err_mean']:.2f} +/- {agg['mean_rel_err_std']:.2f} %")
        print(f"  Correlation: {agg['correlation_mean']:.4f} +/- {agg['correlation_std']:.4f}")
        print(f"\nMAE by Depth Range:")
        print(f"  Near (<20m):  {agg['mae_near_mean']:.3f} +/- {agg['mae_near_std']:.3f} m")
        print(f"  Mid (20-50m): {agg['mae_mid_mean']:.3f} +/- {agg['mae_mid_std']:.3f} m")
        print(f"  Far (>50m):   {agg['mae_far_mean']:.3f} +/- {agg['mae_far_std']:.3f} m")
        print("=" * 60)

        # Save stats to file
        stats_file = output_dir / 'aggregate_stats.txt'
        with open(stats_file, 'w') as f:
            f.write("AGGREGATE STATISTICS (Metric3D vs UniDepth)\n")
            f.write(f"Samples analyzed: {len(all_stats)}\n\n")
            for key, value in sorted(agg.items()):
                f.write(f"{key}: {value:.4f}\n")
        print(f"\nStats saved to {stats_file}")

    else:
        # Generate visualizations
        import random
        random.seed(42)
        selected = random.sample(common_files, min(args.num_random, len(common_files)))

        all_stats = []
        for i, fname in enumerate(selected, 1):
            base_name = fname.replace('.npy', '')

            # Find corresponding image
            img_path = None
            for view_dir in os.listdir(args.image_dir):
                candidate = osp.join(args.image_dir, view_dir, base_name + '.jpg')
                if osp.exists(candidate):
                    img_path = candidate
                    break

            if img_path is None:
                print(f"Skipping {fname}: image not found")
                continue

            metric3d_path = osp.join(args.metric3d_dir, fname)
            unidepth_path = osp.join(args.unidepth_dir, fname)
            save_path = output_dir / f"comparison_{i:03d}_{base_name}.png"

            print(f"[{i}/{len(selected)}] Processing {base_name}...")
            stats = visualize_comparison(metric3d_path, unidepth_path, img_path,
                                        save_path, args.max_depth, args.resize_h)
            if stats:
                all_stats.append(stats)

        # Print summary
        if all_stats:
            agg = compute_aggregate_stats(all_stats)
            print("\n" + "=" * 50)
            print("SUMMARY (over visualized samples)")
            print("=" * 50)
            print(f"MAE: {agg['mae_mean']:.3f}m | RMSE: {agg['rmse_mean']:.3f}m | Corr: {agg['correlation_mean']:.3f}")
            print("=" * 50)

        print(f"\nDone! Visualizations saved to {output_dir}/")


if __name__ == '__main__':
    main()
