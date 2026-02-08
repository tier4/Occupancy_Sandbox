#!/usr/bin/env python3
"""Visualize SAM3 labels on T4 dataset images.

This script creates side-by-side visualizations with:
- Left: Original image
- Right: Semantic segmentation overlay with legend
"""

import os
import random
import sys
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
from tqdm import tqdm

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import SAM3_CLASSES as CLASS_NAMES, SAM3_COLORS as COLORS, T4_CAMERAS as CAMERA_VIEWS


def build_chunk_mapping(raw_data_root: str) -> dict:
    """Build mapping from chunk name to raw data path.

    Args:
        raw_data_root: Root directory of raw T4 dataset (e.g., /mnt/nvme2/T4_datasets)

    Returns:
        Dictionary mapping chunk_name -> data_path
    """
    chunk_to_path = {}

    # Iterate through date directories
    for date_dir in os.listdir(raw_data_root):
        date_path = os.path.join(raw_data_root, date_dir)
        if not os.path.isdir(date_path):
            continue

        # Iterate through dag directories
        for dag_dir in os.listdir(date_path):
            dag_path = os.path.join(date_path, dag_dir)
            if not os.path.isdir(dag_path):
                continue

            # Look for t4_datasets directory
            t4_datasets_path = os.path.join(dag_path, 't4-dataset-creation.t4_converter', 't4_datasets')
            if not os.path.exists(t4_datasets_path):
                continue

            # Each t4_datasets directory may contain multiple chunks
            for chunk_name in os.listdir(t4_datasets_path):
                chunk_path = os.path.join(t4_datasets_path, chunk_name, 'data')
                if os.path.isdir(chunk_path):
                    chunk_to_path[chunk_name] = chunk_path

    return chunk_to_path


def collect_available_samples(label_root: str, chunk_mapping: dict) -> list:
    """Collect all available sample pairs (label, image).

    Args:
        label_root: Root directory of SAM3 labels
        chunk_mapping: Mapping from chunk name to raw data path

    Returns:
        List of tuples: (label_path, image_path, camera_view, chunk_name, frame_id)
    """
    samples = []

    for chunk_name in os.listdir(label_root):
        chunk_label_path = os.path.join(label_root, chunk_name)
        if not os.path.isdir(chunk_label_path):
            continue

        # Check if we have the corresponding raw data
        if chunk_name not in chunk_mapping:
            continue

        raw_data_path = chunk_mapping[chunk_name]

        # Iterate through camera views
        for cam_view in CAMERA_VIEWS:
            cam_label_path = os.path.join(chunk_label_path, cam_view)
            cam_image_path = os.path.join(raw_data_path, cam_view)

            if not os.path.isdir(cam_label_path) or not os.path.isdir(cam_image_path):
                continue

            # Iterate through label files
            for label_file in os.listdir(cam_label_path):
                if not label_file.endswith('.png'):
                    continue

                frame_id = label_file.replace('.png', '')
                image_file = f"{frame_id}.jpg"

                label_full_path = os.path.join(cam_label_path, label_file)
                image_full_path = os.path.join(cam_image_path, image_file)

                if os.path.exists(image_full_path):
                    samples.append((label_full_path, image_full_path, cam_view, chunk_name, frame_id))

    return samples


def sample_with_view_coverage(samples: list, num_samples: int, seed: int = 42) -> list:
    """Sample ensuring coverage of all camera views.

    Args:
        samples: List of all available samples
        num_samples: Number of samples to select
        seed: Random seed

    Returns:
        Selected samples with balanced view coverage
    """
    random.seed(seed)

    # Group samples by camera view
    by_view = defaultdict(list)
    for sample in samples:
        cam_view = sample[2]
        by_view[cam_view].append(sample)

    # Calculate samples per view
    num_views = len(by_view)
    base_per_view = num_samples // num_views
    remainder = num_samples % num_views

    selected = []
    for i, (view, view_samples) in enumerate(by_view.items()):
        # Give extra samples to first few views if there's a remainder
        n = base_per_view + (1 if i < remainder else 0)
        n = min(n, len(view_samples))
        selected.extend(random.sample(view_samples, n))

    # Shuffle final selection
    random.shuffle(selected)

    return selected


def visualize_single(label_path: str, image_path: str, save_path: str,
                     cam_view: str, chunk_name: str, frame_id: str, alpha: float = 0.5):
    """Create visualization for a single sample.

    Args:
        label_path: Path to semantic label PNG
        image_path: Path to original image
        save_path: Path to save visualization
        cam_view: Camera view name
        chunk_name: Chunk name
        frame_id: Frame ID
        alpha: Overlay transparency (not used, kept for compatibility)
    """
    # Load data
    label = np.array(Image.open(label_path))
    image = np.array(Image.open(image_path))

    # Create colored segmentation (pure segmentation, no overlay)
    colored_seg = COLORS[label]

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Left: Original image
    axes[0].imshow(image)
    axes[0].set_title(f'Original Image\n{cam_view}', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # Right: Pure segmentation (no overlay)
    axes[1].imshow(colored_seg)
    axes[1].set_title(f'SAM3 Segmentation\nChunk: {chunk_name[:50]}...', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    # Adjust layout
    plt.tight_layout(rect=[0, 0.18, 1, 0.98])

    # Get unique classes in this image
    unique_classes = np.unique(label)

    # Calculate statistics
    total_pixels = label.size
    class_stats = []
    for cls_id in unique_classes:
        if cls_id == 0:  # Skip background for stats display
            continue
        pct = np.sum(label == cls_id) / total_pixels * 100
        class_stats.append((cls_id, CLASS_NAMES[cls_id], pct))

    # Sort by percentage
    class_stats.sort(key=lambda x: -x[2])

    # Create legend patches (only for classes present in image)
    legend_patches = []
    for cls_id in sorted(unique_classes):
        color = COLORS[cls_id] / 255.0
        name = CLASS_NAMES[cls_id]
        pct = np.sum(label == cls_id) / total_pixels * 100
        legend_patches.append(Patch(facecolor=color, edgecolor='black',
                                    label=f'{cls_id}: {name} ({pct:.1f}%)'))

    # Add legend at bottom
    fig.legend(handles=legend_patches,
               loc='lower center',
               bbox_to_anchor=(0.5, 0.0),
               ncol=min(6, len(legend_patches)),
               fontsize=9,
               framealpha=0.95,
               title=f'Class Legend - Frame: {frame_id} | Resolution: {label.shape[0]}×{label.shape[1]}',
               title_fontsize=10)

    # Save
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize SAM3 labels on T4 dataset')
    parser.add_argument('--raw_data_root', type=str, default='/mnt/nvme2/T4_datasets',
                        help='Root directory of raw T4 dataset')
    parser.add_argument('--label_root', type=str, default='/mnt/nvme3/T4_datasets_sam3',
                        help='Root directory of SAM3 labels')
    parser.add_argument('--output_dir', type=str, default='visualizations/sam3_t4',
                        help='Output directory for visualizations')
    parser.add_argument('--num_samples', type=int, default=100,
                        help='Number of random samples to visualize')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Overlay transparency (0-1)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Building chunk mapping from raw data...")
    chunk_mapping = build_chunk_mapping(args.raw_data_root)
    print(f"Found {len(chunk_mapping)} chunks in raw data")

    print("\nCollecting available sample pairs...")
    samples = collect_available_samples(args.label_root, chunk_mapping)
    print(f"Found {len(samples)} valid sample pairs")

    if len(samples) == 0:
        print("No valid samples found! Check paths and data structure.")
        return

    # Print view distribution
    view_counts = defaultdict(int)
    for s in samples:
        view_counts[s[2]] += 1
    print("\nSample distribution by camera view:")
    for view, count in sorted(view_counts.items()):
        print(f"  {view}: {count}")

    print(f"\nSelecting {args.num_samples} samples with balanced view coverage...")
    selected = sample_with_view_coverage(samples, args.num_samples, args.seed)

    # Print selected view distribution
    selected_view_counts = defaultdict(int)
    for s in selected:
        selected_view_counts[s[2]] += 1
    print("\nSelected sample distribution by camera view:")
    for view, count in sorted(selected_view_counts.items()):
        print(f"  {view}: {count}")

    print(f"\nGenerating visualizations...")
    for i, (label_path, image_path, cam_view, chunk_name, frame_id) in enumerate(tqdm(selected)):
        save_name = f"{i+1:03d}_{cam_view}_{chunk_name[:30]}_{frame_id}.png"
        save_path = output_dir / save_name

        try:
            visualize_single(label_path, image_path, str(save_path),
                           cam_view, chunk_name, frame_id, args.alpha)
        except Exception as e:
            print(f"\nError processing {label_path}: {e}")
            continue

    print(f"\nDone! Visualizations saved to {output_dir}/")


if __name__ == '__main__':
    main()
