# Occupancy Sandbox

Multi-GPU ground truth generation toolkit for 3D occupancy prediction in autonomous driving.

Generates depth maps, semantic segmentation masks, and visual features from state-of-the-art foundation models (SAM3, Depth Anything 3, DINOv3, FeatUp, etc.) across nuScenes and T4 datasets.

## Architecture

```
Occupancy_Sandbox/
├── pyproject.toml                  # Package config & dependencies
├── AGENTS.md                       # AI agent operating guide
│
├── tools/
│   ├── constants.py                # Shared class taxonomies, palettes, prompts
│   ├── find_invalid_pngs.py        # PNG integrity checker (multiprocess)
│   │
│   ├── gt_generators/              # ★ Core framework
│   │   ├── base_generator.py       # ABC: BaseGenerator, FeatureGenerator,
│   │   │                           #       DepthGenerator, SegmentationGenerator
│   │   ├── generate.py             # Python CLI entry point
│   │   ├── generate.sh             # Shell launcher (env management)
│   │   ├── env_config.yaml         # Environment path template
│   │   ├── sam3_class_config.json  # SAM3 prompt → class mapping (JSON)
│   │   ├── convert_npy_to_png.py   # NPY → PNG lossless compression tool
│   │   ├── visualize_features.py   # Feature comparison visualizer
│   │   │
│   │   └── generators/             # Individual generator implementations
│   │       ├── featup.py           # FeatUp CLIP features
│   │       ├── dinotxt.py          # DINOtxt + text similarity
│   │       ├── dinov3.py           # DINOv3 ViT-7B features
│   │       ├── dinov3clip.py       # DINOv3CLIP pixel adapter
│   │       ├── grounded_sam2.py    # Grounded SAM2 segmentation
│   │       ├── sam3.py             # SAM3 segmentation (canonical prompts)
│   │       ├── sam3_trt.py         # SAM3 TensorRT-accelerated
│   │       ├── sam3_t4.py          # SAM3 for T4 datasets
│   │       ├── sam3_t4_trt.py      # SAM3 TRT for T4
│   │       ├── sam3_t4_trt_fast.py # SAM3 TRT + batch + async I/O
│   │       ├── metric3d.py         # Metric3D depth maps
│   │       ├── da3.py              # Depth Anything 3
│   │       ├── da3_t4.py           # DA3 for T4 datasets
│   │       ├── unidepth.py         # UniDepth V2
│   │       ├── moge_depth.py       # MoGe-2 ViT-L depth
│   │       ├── priorda_t4.py       # Prior-DA (sparse LiDAR prior)
│   │       └── text_prototypes.py  # Text embedding generation
│   │
│   └── visualization_tools/        # Visualization & comparison scripts
│       ├── visualize_depth.py
│       ├── visualize_depth_comparison.py
│       ├── visualize_depth_3way_comparison.py
│       ├── visualize_metric3d_unidepth_comparison.py
│       ├── visualize_sam2_sam3_comparison.py
│       ├── visualize_sam3_t4.py
│       ├── visualize_grounded_sam2.py
│       ├── visualize_featup.py
│       ├── visualize_dinov3_comparison.py
│       ├── visualize_occ.py
│       └── visualize.py            # 3D occupancy (Mayavi)
│
├── anyup/          # [external] AnyUp feature upsampler (git subdir)
├── dinov3clip/     # [external] DINOv3 CLIP pixel adapter (git subdir)
└── trt-sam3/       # [external] SAM3 TensorRT C++ runtime (git subdir)
```

## Quick Start

### 1. Generate Ground Truth

All generators are invoked through a unified shell script that handles Python environment switching automatically:

```bash
cd tools/gt_generators

# List available generators
python generate.py list

# nuScenes — depth
./generate.sh da3 --num_gpus 8 --single
./generate.sh metric3d --num_gpus 8
./generate.sh unidepth --num_gpus 8

# nuScenes — segmentation
./generate.sh sam3 --num_gpus 8 --confidence 0.3
./generate.sh grounded_sam2 --num_gpus 8

# nuScenes — features
./generate.sh featup --num_gpus 8
./generate.sh dinotxt --num_gpus 8 --text_sim_only

# T4 datasets
./generate.sh priorda_t4 --ann_file /path/to/t4_infos_val.pkl
./generate.sh sam3_t4_trt_fast --num_gpus 8 --batch_size 4
```

### 2. Visualize Results

```bash
cd tools/visualization_tools

# Depth map grid
python visualize_depth.py --mode grid --num_samples 6 --with_rgb

# Depth model comparison
python visualize_depth_comparison.py --num_random 10

# Segmentation comparison
python visualize_sam2_sam3_comparison.py --num_random 5

# 3D occupancy
python visualize_occ.py --pred_dir /path/to/predictions
```

### 3. Environment Setup

Each generator may require a different Python environment (different CUDA/model dependencies). Configure environment paths once:

```bash
cp tools/gt_generators/env_config.yaml tools/gt_generators/env_config.local.yaml
# Edit env_config.local.yaml with your venv/conda paths
```

## Available Generators

### Features

| Generator | Output Shape | Format | Description |
|-----------|-------------|--------|-------------|
| `featup` | `(512, 27, 48)` | float32 | FeatUp CLIP features |
| `dinotxt` | `(1024, 27, 48)` | float32 | DINOtxt + text similarity maps |
| `dinov3` | `(C, H, W)` | float32 | DINOv3 ViT-7B patch features |
| `dinov3clip` | `(768, H, W)` | int8 | DINOv3CLIP pixel-aligned features |
| `text_prototypes` | `(21, D)` | float32 | Text prototype embeddings |

### Segmentation

| Generator | Output Shape | Format | Description |
|-----------|-------------|--------|-------------|
| `sam3` | `(H, W)` | uint8 | SAM3 open-vocabulary (17 classes) |
| `sam3_trt` | `(H, W)` | uint8 | SAM3 TensorRT ~10× faster |
| `sam3_t4` | `(H, W)` | uint8/png | SAM3 for T4 datasets |
| `sam3_t4_trt_fast` | `(H, W)` | png | SAM3 TRT + batch + async I/O |
| `grounded_sam2` | `(H, W)` | uint8 | Grounded SAM2 segmentation |

### Depth

| Generator | Output Shape | Format | Description |
|-----------|-------------|--------|-------------|
| `metric3d` | `(H, W)` | float32 | Metric3D metric depth |
| `da3` | `(H, W)` | float32 | Depth Anything 3 |
| `da3_t4` | `(H, W)` | float32 | DA3 for T4 datasets |
| `unidepth` | `(H, W)` | float32 | UniDepth V2 |
| `moge` | `(H, W)` | float32 | MoGe-2 ViT-L |
| `priorda_t4` | `(H, W)` | float32 | Prior-DA with sparse LiDAR prior |

## Key Design Decisions

- **Multi-GPU by default**: All generators distribute work across 8 GPUs via `torch.multiprocessing`.
- **Environment isolation**: Each model runs in its own venv/conda env, managed by `generate.sh` + `env_config.local.yaml`.
- **Resume support**: All generators skip existing output files. Re-run the same command to continue.
- **Lazy imports**: `generators/__init__.py` uses `__getattr__` to avoid loading all model dependencies at once.
- **Single source of truth**: Prompt lists centralized in `sam3.py`; class taxonomies and palettes in `tools/constants.py`.

## External Dependencies

These directories are independent git repositories and **not tracked** by this repo's git:

| Directory | Repository | Purpose |
|-----------|-----------|---------|
| `anyup/` | [wimmerth/anyup](https://github.com/wimmerth/anyup) | Feature upsampling model |
| `dinov3clip/` | DINOv3 CLIP Adapter | Pixel-level DINO→CLIP alignment |
| `trt-sam3/` | TRT-SAM3 | TensorRT-accelerated SAM3 C++ runtime |

## Documentation

- [GT Generators Guide](tools/gt_generators/README.md) — detailed generator docs and architecture
- [Visualization Guide](tools/visualization_tools/VISUALIZATION_GUIDE.md) — how to use visualization tools
- [Agent Guidelines](AGENTS.md) — operating manual for AI coding agents

## License

MIT
