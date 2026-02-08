# Visualization Tools

可视化工具集，用于检查各类 ground truth 生成结果的质量。

## Tool Summary

| Script | Description | Dataset | Dependencies |
|--------|-------------|---------|-------------|
| `visualize.py` | 3D occupancy voxel rendering (pred & GT) | Any | Mayavi |
| `visualize_occ.py` | Professional 3D occupancy (FlashOCC-style) | Any | Open3D |
| `visualize_depth.py` | Depth map grid / single / statistics | nuScenes | matplotlib |
| `visualize_depth_comparison.py` | DA3 vs Metric3D depth comparison | nuScenes | matplotlib |
| `visualize_depth_3way_comparison.py` | DA3 (no cam) vs DA3 (cam) vs Metric3D | nuScenes | matplotlib |
| `visualize_metric3d_unidepth_comparison.py` | Metric3D vs UniDepth comparison | nuScenes | matplotlib |
| `visualize_featup.py` | FeatUp feature channel visualization | nuScenes | matplotlib |
| `visualize_dinov3_comparison.py` | DINOv3 vs FeatUp feature comparison | nuScenes | matplotlib |
| `visualize_grounded_sam2.py` | Grounded SAM2 segmentation overlay | nuScenes | matplotlib |
| `visualize_sam2_sam3_comparison.py` | SAM2 vs SAM3 segmentation diff | nuScenes | matplotlib |
| `visualize_sam3_t4.py` | SAM3 segmentation overlay on T4 | T4 | matplotlib |

> All color palettes and class names are imported from `tools.constants` — see [tools/constants.py](../constants.py).

---

## Quick Examples

### Depth

```bash
# Metric3D depth map grid with RGB
python -m tools.visualization_tools.visualize_depth --mode grid --num_samples 6 --with_rgb

# DA3 vs Metric3D comparison
python -m tools.visualization_tools.visualize_depth_comparison --num_random 6

# Metric3D vs UniDepth (stats only)
python -m tools.visualization_tools.visualize_metric3d_unidepth_comparison --stats_only --num_stats 1000
```

### Segmentation

```bash
# Grounded SAM2 overlay (single image)
python -m tools.visualization_tools.visualize_grounded_sam2 --mask path/to/mask.npy --alpha 0.5

# Grounded SAM2 overlay (batch random)
python -m tools.visualization_tools.visualize_grounded_sam2 --num_samples 10

# SAM2 vs SAM3 comparison
python -m tools.visualization_tools.visualize_sam2_sam3_comparison --num_random 10

# SAM3 on T4 dataset
python -m tools.visualization_tools.visualize_sam3_t4 --num_samples 50
```

### 3D Occupancy

```bash
# FlashOCC-style 3D rendering (6-camera + pred/GT composite)
python -m tools.visualization_tools.visualize_occ "work_dirs/*.pkl" --max_samples 10

# Mayavi voxel rendering
python -m tools.visualization_tools.visualize "work_dirs/*.pkl" --save
```

### Features

```bash
# FeatUp feature channels (hardcoded paths)
python -m tools.visualization_tools.visualize_featup

# DINOv3 vs FeatUp comparison (hardcoded paths)
python -m tools.visualization_tools.visualize_dinov3_comparison
```

---

## Script Reference

### visualize_depth.py

Visualize `.npy` depth maps from any depth generator.

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | `grid` | `single`, `grid`, or `stats` |
| `--depth_dir` | `data/nuscenes_metric3d` | Depth `.npy` directory |
| `--nuscenes_root` | `data/nuscenes` | nuScenes root |
| `--num_samples` | `6` | Number of samples (grid mode) |
| `--depth_file` | — | Specific file (single mode) |
| `--save_dir` | `visualizations` | Output directory |
| `--with_rgb` | `False` | Show RGB alongside depth |
| `--no_show` | `False` | Suppress interactive display |

### visualize_depth_comparison.py

DA3 vs Metric3D side-by-side with difference map, MAE/RMSE statistics.

| Argument | Default | Description |
|----------|---------|-------------|
| `--image` | — | Specific image to compare |
| `--da3_dir` | `data/nuscenes_da3` | DA3 depth directory |
| `--metric3d_dir` | `data/nuscenes_metric3d` | Metric3D depth directory |
| `--output_dir` | `visualizations/depth_comparison` | Output |
| `--max_depth` | `80` | Max depth for normalization |
| `--num_random` | — | Random samples count |

### visualize_depth_3way_comparison.py

Three-way comparison: DA3 (no camera intrinsics) vs DA3 (with intrinsics) vs Metric3D.

| Argument | Default | Description |
|----------|---------|-------------|
| `--da3_nocam_dir` | `data/nuscenes_da3/` | DA3 without camera info |
| `--da3_cam_dir` | `data/nuscenes_da3_with_cam/` | DA3 with camera info |
| `--metric3d_dir` | `data/nuscenes_metric3d/` | Metric3D directory |
| `--output_dir` | `visualizations/depth_3way_comparison/` | Output |
| `--num_random` | `6` | Number of samples |

### visualize_metric3d_unidepth_comparison.py

Metric3D vs UniDepth with per-range error analysis (near / mid / far) and correlation.

| Argument | Default | Description |
|----------|---------|-------------|
| `--metric3d_dir` | `/mnt/nvme0/data/nuscenes_metric3d` | Metric3D directory |
| `--unidepth_dir` | `/mnt/nvme0/data/nuscenes_unidepth` | UniDepth directory |
| `--output_dir` | `visualizations/metric3d_unidepth_comparison` | Output |
| `--stats_only` | `False` | Only compute statistics |
| `--num_stats` | `1000` | Number of samples for stats |
| `--num_random` | `10` | Number of visual samples |

### visualize_grounded_sam2.py

Segmentation mask overlay with legend and class statistics.

| Argument | Default | Description |
|----------|---------|-------------|
| `--mask` | — | Single `.npy` mask file |
| `--image` | — | Corresponding RGB image |
| `--output` | — | Output path |
| `--alpha` | `0.5` | Overlay transparency |
| `--mask_dir` | `nuscenes_grounded_sam2` | Batch mask directory |
| `--num_samples` | `5` | Batch mode sample count |

### visualize_sam2_sam3_comparison.py

SAM2 vs SAM3 diff analysis (green = SAM3-only, red = SAM2-only, yellow = different class).

| Argument | Default | Description |
|----------|---------|-------------|
| `--image` | — | Specific image |
| `--sam2_mask_dir` | `nuscenes_grounded_sam2` | SAM2 mask directory |
| `--sam3_mask_dir` | `nuscenes_sam3` | SAM3 mask directory |
| `--output_dir` | `visualizations/sam2_sam3_comparison` | Output |
| `--alpha` | `0.5` | Overlay transparency |
| `--num_random` | — | Random samples count |

### visualize_sam3_t4.py

SAM3 segmentation on T4 dataset, side-by-side original vs overlay.

| Argument | Default | Description |
|----------|---------|-------------|
| `--raw_data_root` | `/mnt/nvme2/T4_datasets` | T4 raw data root |
| `--label_root` | `/mnt/nvme3/T4_datasets_sam3` | SAM3 label root |
| `--output_dir` | `visualizations/sam3_t4` | Output |
| `--num_samples` | `100` | Number of samples |
| `--alpha` | `0.5` | Overlay transparency |
| `--seed` | `42` | Random seed |

### visualize_occ.py

Professional 3D occupancy rendering using Open3D (FlashOCC-style composite image).

| Argument | Default | Description |
|----------|---------|-------------|
| `path` | — | Glob pattern for `.pkl` files |
| `--save_path` | `visualizations/occ3d` | Output directory |
| `--cam_height` | `225` | Camera image height in composite |
| `--cam_width` | `400` | Camera image width in composite |
| `--occ_size` | `600` | Occupancy render size |
| `--max_samples` | — | Max number of samples |

### visualize.py

3D voxel rendering using Mayavi (prediction and ground truth).

| Argument | Default | Description |
|----------|---------|-------------|
| `path` | — | Glob pattern for `.pkl` files |
| `--save` | `False` | Save to file instead of showing |

### visualize_featup.py / visualize_dinov3_comparison.py

Both have **hardcoded paths** — edit the scripts directly to change data directories.

- **visualize_featup.py**: Shows top-k feature channels with optional RGB overlay.
- **visualize_dinov3_comparison.py**: Per-channel comparison between DINOv3 and FeatUp features.

---

## Color Palette

All visualization tools use the **OCC3D-nuScenes 18-class** or **T4 18-class** color palette defined in `tools/constants.py`. To modify colors or class names, edit that single file.
