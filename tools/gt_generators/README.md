# Ground Truth Generators

Unified multi-GPU framework for generating depth, segmentation, and feature ground truth from vision foundation models.

## Usage

### Shell Launcher (Recommended)

`generate.sh` reads `env_config.local.yaml` to activate the correct Python environment for each generator:

```bash
# Setup (one-time)
cp env_config.yaml env_config.local.yaml
# Edit env_config.local.yaml with your environment paths

# Run generators
./generate.sh featup --num_gpus 8
./generate.sh da3 --num_gpus 8 --single
./generate.sh sam3 --num_gpus 8 --confidence 0.3
./generate.sh priorda_t4 --ann_file /path/to/t4_infos_val.pkl
```

### Python CLI

If you already have the correct environment activated:

```bash
python generate.py list            # Show available generators
python generate.py featup --num_gpus 8
```

## Generator Inventory

| Name | Type | Base Class | nuScenes | T4 | TRT |
|------|------|-----------|:--------:|:--:|:---:|
| `featup` | Feature | `FeatureGenerator` | ✓ | | |
| `dinotxt` | Feature | `FeatureGenerator` | ✓ | | |
| `dinov3` | Feature | `FeatureGenerator` | ✓ | | |
| `dinov3clip` | Feature | `FeatureGenerator` | | ✓ | |
| `text_prototypes` | Feature | Custom | ✓ | | |
| `grounded_sam2` | Segmentation | `SegmentationGenerator` | ✓ | | |
| `sam3` | Segmentation | `SegmentationGenerator` | ✓ | | |
| `sam3_trt` | Segmentation | `SegmentationGenerator` | ✓ | | ✓ |
| `sam3_t4` | Segmentation | `SegmentationGenerator` | | ✓ | |
| `sam3_t4_trt` | Segmentation | `SegmentationGenerator` | | ✓ | ✓ |
| `sam3_t4_trt_fast` | Segmentation | Custom | | ✓ | ✓ |
| `metric3d` | Depth | `DepthGenerator` | ✓ | | |
| `da3` | Depth | `DepthGenerator` | ✓ | | |
| `da3_t4` | Depth | Custom | | ✓ | |
| `unidepth` | Depth | `DepthGenerator` | ✓ | | |
| `moge` | Depth | `DepthGenerator` | ✓ | | |
| `priorda_t4` | Depth | Custom | | ✓ | |

## Architecture

### Class Hierarchy

```
BaseGenerator (ABC)
├── FeatureGenerator      → save_results() saves float32 features
├── SegmentationGenerator → save_results() saves uint8 masks
└── DepthGenerator        → save_results() saves float32 depth

Each concrete generator implements:
  - load_model(gpu_id) → (model, device)
  - process_image(model, device, image_path, **kwargs) → dict
```

### Common Options

```
--num_gpus N          Number of GPUs (default: 8)
--max_images N        Process only first N images (testing)
--output_dir DIR      Output directory
--no_skip_existing    Force reprocess all images
--batch_size N        Batch size per GPU
```

### Generator-Specific Options

```bash
# dinotxt
./generate.sh dinotxt --text_sim_only    # Only text similarity maps

# da3
./generate.sh da3 --single               # Single-image (better metric depth)
./generate.sh da3 --process_res 1600

# sam3
./generate.sh sam3 --confidence 0.3

# grounded_sam2
./generate.sh grounded_sam2 --box_threshold 0.35

# unidepth
./generate.sh unidepth --model_name lpiccinelli/unidepth-v2-vitl14
```

## Environment Configuration

Different models require different Python environments. Create `env_config.local.yaml`:

```yaml
# Path to venv or conda env name
featup: /path/to/gausstr_env
dinotxt: /path/to/dinov3_env
sam3: /path/to/sam3_env
sam3_trt: /path/to/trt-sam3/.venv
da3: /path/to/da3_env
metric3d: ""     # Empty = use current Python
```

## Output Formats

| Type | Shape | dtype | Extension | Example |
|------|-------|-------|-----------|---------|
| Features | `(C, H, W)` | float32 | `.npy` | `(512, 27, 48)` for FeatUp |
| Segmentation | `(H, W)` | uint8 | `.npy` / `.png` | Class indices 0–17 |
| Depth | `(H, W)` | float32 | `.npy` | Metric depth in meters |

## Utilities

- **`convert_npy_to_png.py`** — Lossless NPY→PNG conversion for segmentation masks (99.4% space saving).
- **`visualize_features.py`** — Side-by-side PCA + semantic prediction comparison.
- **`sam3_class_config.json`** — SAM3 prompt→class mapping in JSON format.
