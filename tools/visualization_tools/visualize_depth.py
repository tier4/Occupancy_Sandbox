import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import argparse
from pathlib import Path
import random
from PIL import Image


def get_rgb_path_from_depth(depth_path, nuscenes_root='data/nuscenes'):
    """Convert depth file path to corresponding RGB image path."""
    filename = Path(depth_path).stem
    # Parse filename: scene__camera__timestamp
    parts = filename.split('__')
    if len(parts) == 3:
        scene, camera, timestamp = parts
        # Construct RGB path
        rgb_path = os.path.join(nuscenes_root, 'samples', camera, f'{filename}.jpg')
        return rgb_path if os.path.exists(rgb_path) else None
    return None


def visualize_depth_map(depth_path, save_path=None, show=True, nuscenes_root='data/nuscenes'):
    """Visualize a single depth map with optional RGB image."""
    # Load depth map
    depth = np.load(depth_path)

    # Try to load RGB image
    rgb_path = get_rgb_path_from_depth(depth_path, nuscenes_root)
    has_rgb = rgb_path is not None

    if has_rgb:
        rgb_img = Image.open(rgb_path)
        # Create figure with 3 subplots
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # Plot RGB image
        axes[0].imshow(rgb_img)
        axes[0].set_title(f'Original RGB Image\n{Path(depth_path).stem}', fontsize=9)
        axes[0].axis('off')

        # Plot depth map with jet colormap
        im1 = axes[1].imshow(depth, cmap='jet', vmin=0, vmax=80)
        axes[1].set_title(f'Depth Map - Jet Colormap', fontsize=9)
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], label='Depth (m)', fraction=0.046, pad=0.04)

        # Plot depth map with viridis colormap
        im2 = axes[2].imshow(depth, cmap='viridis', vmin=0, vmax=80)
        axes[2].set_title(f'Depth Map - Viridis Colormap', fontsize=9)
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], label='Depth (m)', fraction=0.046, pad=0.04)
    else:
        # Create figure with 2 subplots (no RGB)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Plot depth map with jet colormap
        im1 = axes[0].imshow(depth, cmap='jet', vmin=0, vmax=80)
        axes[0].set_title(f'Depth Map - Jet Colormap\n{Path(depth_path).stem}', fontsize=10)
        axes[0].axis('off')
        plt.colorbar(im1, ax=axes[0], label='Depth (m)', fraction=0.046, pad=0.04)

        # Plot depth map with viridis colormap
        im2 = axes[1].imshow(depth, cmap='viridis', vmin=0, vmax=80)
        axes[1].set_title(f'Depth Map - Viridis Colormap\n{Path(depth_path).stem}', fontsize=10)
        axes[1].axis('off')
        plt.colorbar(im2, ax=axes[1], label='Depth (m)', fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def visualize_multiple_depths(depth_dir, num_samples=6, save_dir=None, show=True,
                             nuscenes_root='data/nuscenes', with_rgb=False):
    """Visualize multiple random depth maps in a grid."""
    depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith('.npy')])

    # Sample random files
    sampled_files = random.sample(depth_files, min(num_samples, len(depth_files)))

    if with_rgb:
        # Create grid with RGB and depth side by side
        cols = 2
        rows = len(sampled_files)
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)

        for idx, depth_file in enumerate(sampled_files):
            depth_path = os.path.join(depth_dir, depth_file)
            depth = np.load(depth_path)

            # Try to load RGB
            rgb_path = get_rgb_path_from_depth(depth_path, nuscenes_root)

            # Plot RGB if available
            if rgb_path and os.path.exists(rgb_path):
                rgb_img = Image.open(rgb_path)
                axes[idx, 0].imshow(rgb_img)
                axes[idx, 0].set_title(f'RGB - {Path(depth_file).stem}', fontsize=7)
            else:
                axes[idx, 0].text(0.5, 0.5, 'RGB Not Found',
                                ha='center', va='center', fontsize=12)
            axes[idx, 0].axis('off')

            # Plot depth
            im = axes[idx, 1].imshow(depth, cmap='jet', vmin=0, vmax=80)
            axes[idx, 1].set_title(f'Depth Map', fontsize=7)
            axes[idx, 1].axis('off')
            plt.colorbar(im, ax=axes[idx, 1], label='Depth (m)',
                        fraction=0.046, pad=0.04, shrink=0.8)
    else:
        # Original grid layout (depth only)
        cols = 3
        rows = (len(sampled_files) + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(18, 5*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)

        for idx, depth_file in enumerate(sampled_files):
            depth_path = os.path.join(depth_dir, depth_file)
            depth = np.load(depth_path)

            row = idx // cols
            col = idx % cols

            im = axes[row, col].imshow(depth, cmap='jet', vmin=0, vmax=80)
            axes[row, col].set_title(f'{Path(depth_file).stem}', fontsize=8)
            axes[row, col].axis('off')
            plt.colorbar(im, ax=axes[row, col], label='Depth (m)',
                        fraction=0.046, pad=0.04, shrink=0.8)

        # Hide empty subplots
        for idx in range(len(sampled_files), rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row, col].axis('off')

    plt.tight_layout()

    if save_dir:
        filename = 'depth_rgb_grid_visualization.png' if with_rgb else 'depth_grid_visualization.png'
        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved grid visualization to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def visualize_depth_statistics(depth_dir, num_samples=100):
    """Visualize depth statistics across multiple samples."""
    depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith('.npy')])
    sampled_files = random.sample(depth_files, min(num_samples, len(depth_files)))

    all_depths = []
    depth_ranges = []

    print(f"Computing statistics from {len(sampled_files)} depth maps...")
    for depth_file in sampled_files:
        depth_path = os.path.join(depth_dir, depth_file)
        depth = np.load(depth_path)
        all_depths.append(depth.flatten())
        depth_ranges.append((depth.min(), depth.max(), depth.mean()))

    # Concatenate all depths
    all_depths_concat = np.concatenate(all_depths)

    # Create statistics visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Histogram of all depth values
    axes[0, 0].hist(all_depths_concat, bins=100, edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Depth (m)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title(f'Depth Distribution (all samples)\nMean: {all_depths_concat.mean():.2f}m, Std: {all_depths_concat.std():.2f}m')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Min/Max/Mean ranges across samples
    mins, maxs, means = zip(*depth_ranges)
    x = range(len(depth_ranges))
    axes[0, 1].plot(x, mins, label='Min', alpha=0.7)
    axes[0, 1].plot(x, maxs, label='Max', alpha=0.7)
    axes[0, 1].plot(x, means, label='Mean', alpha=0.7)
    axes[0, 1].set_xlabel('Sample Index')
    axes[0, 1].set_ylabel('Depth (m)')
    axes[0, 1].set_title('Depth Range Statistics Across Samples')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Box plot of depth values
    axes[1, 0].boxplot(all_depths_concat[::1000], vert=True, patch_artist=True)
    axes[1, 0].set_ylabel('Depth (m)')
    axes[1, 0].set_title('Depth Value Box Plot (sampled)')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Cumulative distribution
    sorted_depths = np.sort(all_depths_concat)
    cumulative = np.arange(1, len(sorted_depths) + 1) / len(sorted_depths)
    axes[1, 1].plot(sorted_depths, cumulative)
    axes[1, 1].set_xlabel('Depth (m)')
    axes[1, 1].set_ylabel('Cumulative Probability')
    axes[1, 1].set_title('Cumulative Distribution Function')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('depth_statistics.png', dpi=150, bbox_inches='tight')
    print(f"Saved statistics visualization to depth_statistics.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize depth maps from Metric3D')
    parser.add_argument('--depth_dir', type=str,
                       default='data/nuscenes_metric3d',
                       help='Directory containing depth .npy files')
    parser.add_argument('--nuscenes_root', type=str,
                       default='data/nuscenes',
                       help='Root directory of nuScenes dataset')
    parser.add_argument('--mode', type=str, default='grid',
                       choices=['single', 'grid', 'stats'],
                       help='Visualization mode: single, grid, or stats')
    parser.add_argument('--num_samples', type=int, default=6,
                       help='Number of samples to visualize in grid mode')
    parser.add_argument('--depth_file', type=str, default=None,
                       help='Specific depth file to visualize (for single mode)')
    parser.add_argument('--save_dir', type=str, default='visualizations',
                       help='Directory to save visualizations')
    parser.add_argument('--no_show', action='store_true',
                       help='Do not display plots interactively')
    parser.add_argument('--with_rgb', action='store_true',
                       help='Include RGB images in visualization')

    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    if args.mode == 'single':
        if args.depth_file is None:
            # Pick a random file
            depth_files = [f for f in os.listdir(args.depth_dir) if f.endswith('.npy')]
            args.depth_file = random.choice(depth_files)
            print(f"No specific file provided, randomly selected: {args.depth_file}")

        depth_path = os.path.join(args.depth_dir, args.depth_file)
        save_path = os.path.join(args.save_dir, f"{Path(args.depth_file).stem}_vis.png")
        visualize_depth_map(depth_path, save_path, show=not args.no_show,
                          nuscenes_root=args.nuscenes_root)

    elif args.mode == 'grid':
        visualize_multiple_depths(args.depth_dir, args.num_samples,
                                 args.save_dir, show=not args.no_show,
                                 nuscenes_root=args.nuscenes_root,
                                 with_rgb=args.with_rgb)

    elif args.mode == 'stats':
        visualize_depth_statistics(args.depth_dir, num_samples=100)


if __name__ == '__main__':
    main()
