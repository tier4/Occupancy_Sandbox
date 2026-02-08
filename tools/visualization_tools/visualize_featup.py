import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os.path as osp

featup_dir = 'data/nuscenes_featup/'
image_dir = 'data/nuscenes/samples/'
output_dir = 'visualizations/featup/'

os.makedirs(output_dir, exist_ok=True)

def visualize_featup_features(featup_file, image_file=None, num_channels=6):
    """Visualize FeatUp features alongside the original image if available."""

    # Load FeatUp features
    features = np.load(featup_file)
    print(f"Feature shape: {features.shape}")

    # Determine grid size
    if image_file and osp.exists(image_file):
        n_rows = 2
        n_cols = (num_channels + 1) // 2 + 1  # +1 for original image
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
        axes = axes.flatten()

        # Display original image
        img = Image.open(image_file)
        axes[0].imshow(img)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        start_idx = 1
    else:
        n_rows = 2
        n_cols = (num_channels + 1) // 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
        axes = axes.flatten()
        start_idx = 0

    # Visualize first few feature channels
    for i in range(min(num_channels, features.shape[0])):
        feat_channel = features[i]

        # Normalize for visualization
        feat_normalized = (feat_channel - feat_channel.min()) / (feat_channel.max() - feat_channel.min() + 1e-8)

        axes[start_idx + i].imshow(feat_normalized, cmap='viridis')
        axes[start_idx + i].set_title(f'Feature Channel {i}')
        axes[start_idx + i].axis('off')

    # Hide unused subplots
    for i in range(start_idx + num_channels, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    return fig

def main():
    # Get list of feature files
    feature_files = sorted([f for f in os.listdir(featup_dir) if f.endswith('.npy')])

    print(f"Found {len(feature_files)} feature files")

    # Visualize first 5 samples
    num_samples = min(5, len(feature_files))

    for i, feat_file in enumerate(feature_files[:num_samples]):
        print(f"\nProcessing {i+1}/{num_samples}: {feat_file}")

        featup_path = osp.join(featup_dir, feat_file)

        # Try to find corresponding image
        # Feature filename format: scene__camera__timestamp.npy
        # Image filename format: scene__camera__timestamp.jpg
        image_name = feat_file.replace('.npy', '.jpg')

        # Search for image in camera subdirectories
        image_path = None
        if osp.exists(image_dir):
            for cam_dir in os.listdir(image_dir):
                potential_path = osp.join(image_dir, cam_dir, image_name)
                if osp.exists(potential_path):
                    image_path = potential_path
                    break

        # Create visualization
        fig = visualize_featup_features(featup_path, image_path, num_channels=6)

        # Save visualization
        output_path = osp.join(output_dir, feat_file.replace('.npy', '_vis.png'))
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {output_path}")
        plt.close(fig)

    print(f"\nVisualization complete! Check {output_dir} for results.")
    print(f"Generated {num_samples} visualizations.")

if __name__ == '__main__':
    main()
