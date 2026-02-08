"""
Professional 3D Occupancy Visualization using Open3D (FlashOCC style).
Adapted for GaussTR output format.

Layout:
- Row 1: CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT
- Row 2: CAM_BACK_LEFT, CAM_BACK, CAM_BACK_RIGHT
- Row 3-4: Prediction | Ground Truth (side by side)
"""
import os
import sys
import argparse
import pickle
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from rich.progress import track

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import (
    OCC3D_CLASSES as CLASS_NAMES,
    OCC3D_COLORS_RGBA as COLORMAP,
    OCC3D_FREE_LABEL as FREE_LABEL,
)

# Constants
VOXEL_SIZE = [0.4, 0.4, 0.4]
POINT_CLOUD_RANGE = [-40, -40, -1, 40, 40, 5.4]

# Camera order in pkl: FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT
# Desired layout:
# Row 1: FRONT_LEFT(2), FRONT(0), FRONT_RIGHT(1)
# Row 2: BACK_LEFT(4), BACK(3), BACK_RIGHT(5)
CAM_REORDER = [2, 0, 1, 4, 3, 5]


def voxel2points(voxel, occ_show, voxel_size):
    """Convert voxel grid to 3D points."""
    occ_idx = torch.where(occ_show)
    points = torch.cat([
        occ_idx[0][:, None] * voxel_size[0] + POINT_CLOUD_RANGE[0],
        occ_idx[1][:, None] * voxel_size[1] + POINT_CLOUD_RANGE[1],
        occ_idx[2][:, None] * voxel_size[2] + POINT_CLOUD_RANGE[2]
    ], dim=1)
    return points, voxel[occ_idx], occ_idx


def create_voxel_grid(occ_state, occ_show, voxel_size, colors_norm):
    """Create Open3D voxel grid from occupancy."""
    points, labels, _ = voxel2points(
        torch.from_numpy(occ_state),
        torch.from_numpy(occ_show),
        voxel_size
    )

    if len(points) == 0:
        return None

    points = points.numpy()
    labels = labels.numpy()

    # Get colors for each point
    _labels = labels % len(colors_norm)
    point_colors = colors_norm[_labels.astype(int)][:, :3]

    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(point_colors)

    # Create voxel grid from point cloud
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
        pcd, voxel_size=voxel_size[0]
    )

    return voxel_grid


def render_occupancy(occ_state, mask_camera=None, voxel_size=VOXEL_SIZE,
                     width=800, height=800):
    """Render occupancy grid to image using Open3D offscreen rendering."""
    # Gamma pre-correction (sRGB -> Linear space)
    # Open3D applies gamma 1/2.2 on output, so we pre-apply gamma 2.2 to cancel it
    # This ensures rendered colors match the legend exactly
    colors_norm = (COLORMAP / 255.0) ** 2.2

    # Create visibility mask
    if mask_camera is not None:
        occ_show = np.logical_and(occ_state != FREE_LABEL, mask_camera)
    else:
        occ_show = occ_state != FREE_LABEL

    # Create voxel grid
    voxel_grid = create_voxel_grid(occ_state, occ_show, voxel_size, colors_norm)

    # Setup offscreen renderer
    render = o3d.visualization.rendering.OffscreenRenderer(width, height)
    render.scene.set_background([1.0, 1.0, 1.0, 1.0])  # White background

    # Add geometry with unlit material
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.base_color = [1.0, 1.0, 1.0, 1.0]  # Neutral base color

    if voxel_grid is not None:
        render.scene.add_geometry("voxels", voxel_grid, mat)

    # Add ego frame (coordinate axes) at origin - FlashOCC style
    # X-axis: Red (forward), Y-axis: Green (left), Z-axis: Blue (up)
    ego_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=5.0, origin=[0, 0, 0])
    render.scene.add_geometry("ego_frame", ego_frame, mat)

    # Setup camera - bird's eye view with slight angle
    center = np.array([0.0, 0.0, 2.0])
    eye = np.array([-50.0, -50.0, 50.0])  # Camera position
    up = np.array([0.0, 0.0, 1.0])

    render.setup_camera(60.0, center, eye, up)

    # Render
    img = render.render_to_image()
    img = np.asarray(img)
    # Open3D outputs RGB after gamma correction - matches legend/camera (also RGB)

    return img


def load_camera_images(img_paths):
    """Load and reorder camera images."""
    imgs = []
    for idx in CAM_REORDER:
        if idx < len(img_paths):
            path = img_paths[idx]
            if os.path.exists(path):
                img = cv2.imread(path)
                if img is not None:
                    imgs.append(img)
                else:
                    imgs.append(None)
            else:
                imgs.append(None)
        else:
            imgs.append(None)
    return imgs


def create_legend(height=400, width=180):
    """Create a color legend for the classes."""
    legend = np.ones((height, width, 3), dtype=np.uint8) * 255

    n_classes = len(CLASS_NAMES)
    box_height = min(25, height // (n_classes + 2))
    start_y = 20

    # Title
    cv2.putText(legend, "Classes", (10, start_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    start_y += 25

    for i, (name, color) in enumerate(zip(CLASS_NAMES, COLORMAP)):
        y = start_y + i * box_height
        if y + box_height > height - 10:
            break
        # Draw color box - convert RGB to BGR for cv2
        bgr_color = color[:3].astype(int).tolist()[::-1]
        cv2.rectangle(legend, (10, y), (30, y + box_height - 3),
                     bgr_color, -1)
        cv2.rectangle(legend, (10, y), (30, y + box_height - 3),
                     (0, 0, 0), 1)
        # Draw class name
        cv2.putText(legend, name[:12], (35, y + box_height - 6),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

    return legend


def create_full_visualization(pred_occ, gt_occ, img_paths=None, mask_camera=None,
                              cam_height=225, cam_width=400, occ_size=600):
    """
    Create full visualization with layout:
    - Row 1: CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT
    - Row 2: CAM_BACK_LEFT, CAM_BACK, CAM_BACK_RIGHT
    - Row 3: Prediction | Ground Truth
    """
    total_width = cam_width * 3  # 1200

    # Load and process camera images
    if img_paths is not None and len(img_paths) >= 6:
        imgs = load_camera_images(img_paths)

        # Resize all camera images
        imgs_resized = []
        for img in imgs:
            if img is not None:
                imgs_resized.append(cv2.resize(img, (cam_width, cam_height)))
            else:
                # Create placeholder
                placeholder = np.ones((cam_height, cam_width, 3), dtype=np.uint8) * 128
                cv2.putText(placeholder, "No Image", (cam_width//3, cam_height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                imgs_resized.append(placeholder)

        # Row 1: Front cameras (FRONT_LEFT, FRONT, FRONT_RIGHT)
        row1 = np.concatenate(imgs_resized[:3], axis=1)

        # Row 2: Back cameras (BACK_LEFT, BACK, BACK_RIGHT) - flipped horizontally
        back_imgs = [img[:, ::-1, :].copy() for img in imgs_resized[3:6]]
        row2 = np.concatenate(back_imgs, axis=1)

        # Add camera labels
        labels_row1 = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT']
        labels_row2 = ['CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']

        for i, label in enumerate(labels_row1):
            cv2.putText(row1, label, (i * cam_width + 10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(row1, label, (i * cam_width + 10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        for i, label in enumerate(labels_row2):
            cv2.putText(row2, label, (i * cam_width + 10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(row2, label, (i * cam_width + 10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        camera_section = np.concatenate([row1, row2], axis=0)
    else:
        # No camera images - create placeholder
        camera_section = np.ones((cam_height * 2, total_width, 3), dtype=np.uint8) * 200
        cv2.putText(camera_section, "Camera Images Not Available",
                   (total_width // 3, cam_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)

    # Render occupancy predictions
    occ_width = total_width // 2
    occ_height = occ_size

    pred_img = render_occupancy(pred_occ, mask_camera, width=occ_width, height=occ_height)
    gt_img = render_occupancy(gt_occ, mask_camera, width=occ_width, height=occ_height)

    # Add labels to occupancy images
    cv2.putText(pred_img, "Prediction", (20, 40),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(gt_img, "Ground Truth", (20, 40),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    # Combine pred and gt horizontally
    occ_section = np.concatenate([pred_img, gt_img], axis=1)

    # Stack camera and occupancy sections vertically
    # Convert camera section from BGR to RGB to match Open3D output
    camera_section_rgb = cv2.cvtColor(camera_section, cv2.COLOR_BGR2RGB)

    final = np.concatenate([camera_section_rgb, occ_section], axis=0)

    # Add legend on the right side
    # Legend is created with cv2 (BGR), convert to RGB to match rest of image
    legend = create_legend(height=final.shape[0], width=180)
    legend_rgb = cv2.cvtColor(legend, cv2.COLOR_BGR2RGB)
    final = np.concatenate([final, legend_rgb], axis=1)

    return final


def parse_args():
    parser = argparse.ArgumentParser(description='Professional Occupancy Visualization')
    parser.add_argument('path', help='Path to pkl file(s), supports glob patterns')
    parser.add_argument('--save_path', type=str, default='visualizations/occ3d',
                        help='Path to save visualization results')
    parser.add_argument('--cam_height', type=int, default=225,
                        help='Height of camera images')
    parser.add_argument('--cam_width', type=int, default=400,
                        help='Width of camera images')
    parser.add_argument('--occ_size', type=int, default=600,
                        help='Size of occupancy rendering')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to visualize')
    return parser.parse_args()


def main():
    args = parse_args()

    # Find all pkl files
    files = sorted(glob(args.path))
    if not files:
        print(f"No files found matching: {args.path}")
        return

    if args.max_samples:
        files = files[:args.max_samples]

    print(f"Found {len(files)} files to visualize")

    # Create output directory
    os.makedirs(args.save_path, exist_ok=True)

    for file in track(files, description="Rendering..."):
        with open(file, 'rb') as f:
            data = pickle.load(f)

        pred_occ = data['occ_pred']
        gt_occ = data['occ_gt']
        mask_camera = data.get('mask_camera', None)
        img_paths = data.get('img_path', None)

        file_name = os.path.basename(file).split('.')[0]

        # Create full visualization
        img = create_full_visualization(
            pred_occ, gt_occ, img_paths, mask_camera,
            args.cam_height, args.cam_width, args.occ_size
        )

        # Convert RGB to BGR for cv2.imwrite
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        save_path = os.path.join(args.save_path, f"{file_name}.png")
        cv2.imwrite(save_path, img_bgr)

    print(f"\nVisualization saved to: {args.save_path}")


if __name__ == '__main__':
    main()
