"""
Visualize depth map comparisons: DA3 (no cam) vs DA3 (with cam) vs Metric3D.
Creates comprehensive side-by-side comparisons with statistics.
"""
import os
import os.path as osp
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse
import random


def load_depth(depth_path):
    """Load depth map from .npy file."""
    return np.load(depth_path)


def resize_depth(depth, target_h, target_w):
    """Resize depth map using PIL."""
    from PIL import Image
    depth_img = Image.fromarray(depth.astype(np.float32))
    depth_resized = depth_img.resize((target_w, target_h), Image.BILINEAR)
    return np.array(depth_resized)


def compute_statistics(depth1, depth2, name1="Depth1", name2="Depth2"):
    """Compute statistics between two depth maps."""
    # Only compute on valid pixels
    valid_mask = (depth1 > 0) & (depth2 > 0)
    depth1_valid = depth1[valid_mask]
    depth2_valid = depth2[valid_mask]

    if len(depth1_valid) == 0:
        return None

    abs_diff = np.abs(depth1_valid - depth2_valid)
    rel_diff = abs_diff / (depth2_valid + 1e-6)

    stats = {
        'mae': abs_diff.mean(),
        'rmse': np.sqrt((abs_diff ** 2).mean()),
        'median_ae': np.median(abs_diff),
        'mean_rel_err': rel_diff.mean() * 100,
        'valid_pixels': len(depth1_valid),
    }

    return stats


def visualize_3way_comparison(image_path, da3_nocam_path, da3_cam_path, metric3d_path,
                               save_path, resize_h=None):
    """Create 3-way comparison visualization."""
    # Load original image
    img = Image.open(image_path)
    orig_w, orig_h = img.size

    # Load depth maps
    depth_da3_nocam = load_depth(da3_nocam_path)
    depth_da3_cam = load_depth(da3_cam_path)
    depth_metric3d = load_depth(metric3d_path)

    # Resize if requested
    if resize_h is not None:
        resize_w = int(orig_w * resize_h / orig_h)
        img = img.resize((resize_w, resize_h), Image.BILINEAR)
        depth_da3_nocam = resize_depth(depth_da3_nocam, resize_h, resize_w)
        depth_da3_cam = resize_depth(depth_da3_cam, resize_h, resize_w)
        depth_metric3d = resize_depth(depth_metric3d, resize_h, resize_w)

    # Compute statistics
    stats_nocam_vs_metric = compute_statistics(depth_da3_nocam, depth_metric3d, "DA3(no cam)", "Metric3D")
    stats_cam_vs_metric = compute_statistics(depth_da3_cam, depth_metric3d, "DA3(cam)", "Metric3D")
    stats_nocam_vs_cam = compute_statistics(depth_da3_nocam, depth_da3_cam, "DA3(no cam)", "DA3(cam)")

    # Create visualization
    fig = plt.figure(figsize=(24, 16))

    # Row 1: Original + 3 depth maps
    ax1 = plt.subplot(3, 4, 1)
    ax1.imshow(img)
    ax1.set_title('Original Image', fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = plt.subplot(3, 4, 2)
    im2 = ax2.imshow(depth_da3_nocam, cmap='turbo', vmin=0, vmax=80)
    ax2.set_title('DA3 Depth (no cam params)', fontsize=14, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = plt.subplot(3, 4, 3)
    im3 = ax3.imshow(depth_da3_cam, cmap='turbo', vmin=0, vmax=80)
    ax3.set_title('DA3 Depth (with cam params)', fontsize=14, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    ax4 = plt.subplot(3, 4, 4)
    im4 = ax4.imshow(depth_metric3d, cmap='turbo', vmin=0, vmax=80)
    ax4.set_title('Metric3D Depth (reference)', fontsize=14, fontweight='bold')
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    # Row 2: Statistics summary (first position) + Overlays
    ax5 = plt.subplot(3, 4, 5)
    ax5.axis('off')

    if stats_nocam_vs_metric and stats_cam_vs_metric and stats_nocam_vs_cam:
        stats_text = "Statistics Summary:\n\n"
        stats_text += "DA3(no cam) vs Metric3D:\n"
        stats_text += f"  MAE: {stats_nocam_vs_metric['mae']:.2f}m\n"
        stats_text += f"  RMSE: {stats_nocam_vs_metric['rmse']:.2f}m\n"
        stats_text += f"  Rel Error: {stats_nocam_vs_metric['mean_rel_err']:.1f}%\n\n"

        stats_text += "DA3(cam) vs Metric3D:\n"
        stats_text += f"  MAE: {stats_cam_vs_metric['mae']:.2f}m\n"
        stats_text += f"  RMSE: {stats_cam_vs_metric['rmse']:.2f}m\n"
        stats_text += f"  Rel Error: {stats_cam_vs_metric['mean_rel_err']:.1f}%\n\n"

        stats_text += "DA3(no cam) vs DA3(cam):\n"
        stats_text += f"  MAE: {stats_nocam_vs_cam['mae']:.2f}m\n"
        stats_text += f"  RMSE: {stats_nocam_vs_cam['rmse']:.2f}m\n"
        stats_text += f"  Rel Error: {stats_nocam_vs_cam['mean_rel_err']:.1f}%\n\n"

        # Improvement calculation
        improvement = ((stats_nocam_vs_metric['mae'] - stats_cam_vs_metric['mae'])
                      / stats_nocam_vs_metric['mae'] * 100)
        stats_text += f"Improvement with cam params:\n"
        stats_text += f"  MAE reduced by {improvement:.1f}%"

        ax5.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                verticalalignment='center')

    ax6 = plt.subplot(3, 4, 6)
    ax6.imshow(img, alpha=0.5)
    ax6.imshow(depth_da3_nocam, cmap='turbo', alpha=0.5, vmin=0, vmax=80)
    ax6.set_title('DA3 (no cam) Overlay', fontsize=12)
    ax6.axis('off')

    ax7 = plt.subplot(3, 4, 7)
    ax7.imshow(img, alpha=0.5)
    ax7.imshow(depth_da3_cam, cmap='turbo', alpha=0.5, vmin=0, vmax=80)
    ax7.set_title('DA3 (cam) Overlay', fontsize=12)
    ax7.axis('off')

    ax8 = plt.subplot(3, 4, 8)
    ax8.imshow(img, alpha=0.5)
    ax8.imshow(depth_metric3d, cmap='turbo', alpha=0.5, vmin=0, vmax=80)
    ax8.set_title('Metric3D Overlay', fontsize=12)
    ax8.axis('off')

    # Row 3: Empty first cell + Difference maps
    ax9 = plt.subplot(3, 4, 9)
    ax9.axis('off')  # Empty cell for alignment with row 2

    # DA3(no cam) - Metric3D
    ax10 = plt.subplot(3, 4, 10)
    diff1 = depth_da3_nocam - depth_metric3d
    im10 = ax10.imshow(diff1, cmap='RdBu_r', vmin=-10, vmax=10)
    ax10.set_title('Diff: DA3(no cam) - Metric3D', fontsize=12)
    ax10.axis('off')
    plt.colorbar(im10, ax=ax10, fraction=0.046, pad=0.04)

    # DA3(cam) - Metric3D
    ax11 = plt.subplot(3, 4, 11)
    diff2 = depth_da3_cam - depth_metric3d
    im11 = ax11.imshow(diff2, cmap='RdBu_r', vmin=-10, vmax=10)
    ax11.set_title('Diff: DA3(cam) - Metric3D', fontsize=12)
    ax11.axis('off')
    plt.colorbar(im11, ax=ax11, fraction=0.046, pad=0.04)

    # Absolute difference map
    ax12 = plt.subplot(3, 4, 12)
    abs_diff = np.abs(diff2)
    im12 = ax12.imshow(abs_diff, cmap='hot', vmin=0, vmax=5)
    ax12.set_title('Abs Diff: |DA3(cam) - Metric3D|', fontsize=12)
    ax12.axis('off')
    plt.colorbar(im12, ax=ax12, fraction=0.046, pad=0.04)

    # Overall title with filename
    image_name = osp.basename(image_path)
    fig.suptitle(f'3-Way Depth Comparison: {image_name}',
                fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {save_path}")

    return stats_nocam_vs_metric, stats_cam_vs_metric, stats_nocam_vs_cam


def main():
    parser = argparse.ArgumentParser(description='3-way depth comparison visualization')
    parser.add_argument('--image_dir', type=str, default='data/nuscenes/samples/',
                       help='Directory containing original images')
    parser.add_argument('--da3_nocam_dir', type=str, default='data/nuscenes_da3/',
                       help='Directory containing DA3 depth maps without camera params')
    parser.add_argument('--da3_cam_dir', type=str, default='data/nuscenes_da3_with_cam/',
                       help='Directory containing DA3 depth maps with camera params')
    parser.add_argument('--metric3d_dir', type=str, default='data/nuscenes_metric3d/',
                       help='Directory containing Metric3D depth maps')
    parser.add_argument('--output_dir', type=str, default='visualizations/depth_3way_comparison/',
                       help='Output directory for visualizations')
    parser.add_argument('--num_random', type=int, default=6,
                       help='Number of random samples to visualize')
    parser.add_argument('--resize_h', type=int, default=None,
                       help='Resize height (default: None, keep original)')
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Find all available depth maps (must exist in all three directories)
    da3_nocam_files = {osp.basename(f): f for f in os.listdir(args.da3_nocam_dir) if f.endswith('.npy')}
    da3_cam_files = {osp.basename(f): f for f in os.listdir(args.da3_cam_dir) if f.endswith('.npy')}
    metric3d_files = {osp.basename(f): f for f in os.listdir(args.metric3d_dir) if f.endswith('.npy')}

    # Find common files
    common_files = set(da3_nocam_files.keys()) & set(da3_cam_files.keys()) & set(metric3d_files.keys())
    common_files = sorted(list(common_files))

    print(f"Found {len(common_files)} depth maps available in all three directories")

    if len(common_files) == 0:
        print("No common depth maps found! Check your directories.")
        return

    # Sample random files
    if args.num_random < len(common_files):
        selected_files = random.sample(common_files, args.num_random)
    else:
        selected_files = common_files

    print(f"Visualizing {len(selected_files)} samples...\n")

    all_stats_nocam_vs_metric = []
    all_stats_cam_vs_metric = []
    all_stats_nocam_vs_cam = []

    for idx, depth_file in enumerate(selected_files):
        # Parse filename to find image
        # Format: scene_token__camera__timestamp.npy
        parts = depth_file.replace('.npy', '').split('__')
        if len(parts) != 3:
            print(f"Skipping {depth_file}: invalid format")
            continue

        scene_token, camera, timestamp = parts

        # Find image path
        image_name = depth_file.replace('.npy', '.jpg')
        image_path = osp.join(args.image_dir, camera, image_name)

        if not osp.exists(image_path):
            print(f"Skipping {depth_file}: image not found at {image_path}")
            continue

        # Load depth paths
        da3_nocam_path = osp.join(args.da3_nocam_dir, depth_file)
        da3_cam_path = osp.join(args.da3_cam_dir, depth_file)
        metric3d_path = osp.join(args.metric3d_dir, depth_file)

        # Generate visualization
        save_path = osp.join(args.output_dir, f'comparison_{idx:03d}_{depth_file.replace(".npy", ".png")}')

        stats_nocam_vs_metric, stats_cam_vs_metric, stats_nocam_vs_cam = visualize_3way_comparison(
            image_path, da3_nocam_path, da3_cam_path, metric3d_path, save_path, args.resize_h
        )

        if stats_nocam_vs_metric:
            all_stats_nocam_vs_metric.append(stats_nocam_vs_metric)
            all_stats_cam_vs_metric.append(stats_cam_vs_metric)
            all_stats_nocam_vs_cam.append(stats_nocam_vs_cam)

    # Print overall statistics
    print("\n" + "="*80)
    print("OVERALL STATISTICS (averaged over all samples)")
    print("="*80)

    if len(all_stats_nocam_vs_metric) > 0:
        print("\nDA3 (no cam) vs Metric3D:")
        avg_mae_nocam = np.mean([s['mae'] for s in all_stats_nocam_vs_metric])
        avg_rmse_nocam = np.mean([s['rmse'] for s in all_stats_nocam_vs_metric])
        avg_rel_nocam = np.mean([s['mean_rel_err'] for s in all_stats_nocam_vs_metric])
        print(f"  MAE: {avg_mae_nocam:.2f}m")
        print(f"  RMSE: {avg_rmse_nocam:.2f}m")
        print(f"  Relative Error: {avg_rel_nocam:.1f}%")

        print("\nDA3 (with cam) vs Metric3D:")
        avg_mae_cam = np.mean([s['mae'] for s in all_stats_cam_vs_metric])
        avg_rmse_cam = np.mean([s['rmse'] for s in all_stats_cam_vs_metric])
        avg_rel_cam = np.mean([s['mean_rel_err'] for s in all_stats_cam_vs_metric])
        print(f"  MAE: {avg_mae_cam:.2f}m")
        print(f"  RMSE: {avg_rmse_cam:.2f}m")
        print(f"  Relative Error: {avg_rel_cam:.1f}%")

        print("\nDA3 (no cam) vs DA3 (cam):")
        avg_mae_diff = np.mean([s['mae'] for s in all_stats_nocam_vs_cam])
        avg_rmse_diff = np.mean([s['rmse'] for s in all_stats_nocam_vs_cam])
        avg_rel_diff = np.mean([s['mean_rel_err'] for s in all_stats_nocam_vs_cam])
        print(f"  MAE: {avg_mae_diff:.2f}m")
        print(f"  RMSE: {avg_rmse_diff:.2f}m")
        print(f"  Relative Error: {avg_rel_diff:.1f}%")

        print("\n" + "="*80)
        print("IMPROVEMENT WITH CAMERA PARAMETERS:")
        print("="*80)
        improvement_mae = ((avg_mae_nocam - avg_mae_cam) / avg_mae_nocam * 100)
        improvement_rmse = ((avg_rmse_nocam - avg_rmse_cam) / avg_rmse_nocam * 100)
        improvement_rel = ((avg_rel_nocam - avg_rel_cam) / avg_rel_nocam * 100)

        print(f"  MAE reduced by: {improvement_mae:.1f}%")
        print(f"  RMSE reduced by: {improvement_rmse:.1f}%")
        print(f"  Relative Error reduced by: {improvement_rel:.1f}%")
        print("="*80)

    print(f"\n✓ All visualizations saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
