import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os.path as osp

dinov3_dir = 'data/nuscenes_dinov3/'
featup_dir = 'data/nuscenes_featup/'
image_dir = 'data/nuscenes/samples/'
output_dir = 'visualizations/dinov3_comparison/'

os.makedirs(output_dir, exist_ok=True)

def visualize_comparison(dinov3_file, featup_file, image_file=None, num_channels=6):
    """Compare DINOv3 and FeatUp features side by side."""

    # Load features
    dinov3_features = np.load(dinov3_file)  # [4096, 32, 32]
    featup_features = np.load(featup_file)   # [512, 27, 48]

    print(f"DINOv3 shape: {dinov3_features.shape}")
    print(f"FeatUp shape: {featup_features.shape}")

    # Create figure
    n_rows = 2
    n_cols = num_channels + 1 if image_file and osp.exists(image_file) else num_channels

    fig = plt.figure(figsize=(n_cols * 3, n_rows * 6))

    # Display original image if available
    col_idx = 0
    if image_file and osp.exists(image_file):
        img = Image.open(image_file)
        ax = plt.subplot(n_rows, n_cols, 1)
        ax.imshow(img)
        ax.set_title('Original Image', fontsize=14, fontweight='bold')
        ax.axis('off')

        ax = plt.subplot(n_rows, n_cols, n_cols + 1)
        ax.imshow(img)
        ax.set_title('Original Image', fontsize=14, fontweight='bold')
        ax.axis('off')
        col_idx = 1

    # Visualize DINOv3 features (top row)
    for i in range(num_channels):
        feat_channel = dinov3_features[i]
        feat_normalized = (feat_channel - feat_channel.min()) / (feat_channel.max() - feat_channel.min() + 1e-8)

        ax = plt.subplot(n_rows, n_cols, col_idx + i + 1)
        ax.imshow(feat_normalized, cmap='viridis')
        ax.set_title(f'DINOv3 Ch{i}\n(dim=4096, 32×32)', fontsize=10)
        ax.axis('off')

    # Visualize FeatUp features (bottom row)
    for i in range(min(num_channels, featup_features.shape[0])):
        feat_channel = featup_features[i]
        feat_normalized = (feat_channel - feat_channel.min()) / (feat_channel.max() - feat_channel.min() + 1e-8)

        ax = plt.subplot(n_rows, n_cols, n_cols + col_idx + i + 1)
        ax.imshow(feat_normalized, cmap='viridis')
        ax.set_title(f'FeatUp Ch{i}\n(dim=512, 27×48)', fontsize=10)
        ax.axis('off')

    plt.suptitle('Feature Comparison: DINOv3 vs FeatUp', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    return fig

def main():
    # Get list of feature files
    dinov3_files = sorted([f for f in os.listdir(dinov3_dir) if f.endswith('.npy')])
    featup_files = sorted([f for f in os.listdir(featup_dir) if f.endswith('.npy')])

    print(f"Found {len(dinov3_files)} DINOv3 files")
    print(f"Found {len(featup_files)} FeatUp files")

    # Match files (find common samples)
    dinov3_names = {f.replace('.npy', '') for f in dinov3_files}
    featup_names = {f.replace('.npy', '') for f in featup_files}
    common_names = dinov3_names & featup_names

    print(f"Found {len(common_names)} common samples\n")

    # Visualize first 3 common samples
    num_samples = min(3, len(common_names))
    common_list = sorted(list(common_names))[:num_samples]

    for i, name in enumerate(common_list):
        print(f"Processing {i+1}/{num_samples}: {name}")

        dinov3_path = osp.join(dinov3_dir, f'{name}.npy')
        featup_path = osp.join(featup_dir, f'{name}.npy')

        # Try to find corresponding image
        image_name = name + '.jpg'
        image_path = None
        if osp.exists(image_dir):
            for cam_dir in os.listdir(image_dir):
                potential_path = osp.join(image_dir, cam_dir, image_name)
                if osp.exists(potential_path):
                    image_path = potential_path
                    break

        # Create visualization
        fig = visualize_comparison(dinov3_path, featup_path, image_path, num_channels=5)

        # Save
        output_path = osp.join(output_dir, f'{name}_comparison.png')
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}\n")
        plt.close(fig)

    print(f"✓ Comparison visualizations saved to: {output_dir}")

if __name__ == '__main__':
    main()
