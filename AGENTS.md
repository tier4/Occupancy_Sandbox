# Agent Guidelines — Occupancy Sandbox

> Operating manual for AI coding agents working in this repository.
> Read this **before** making any changes.

## Project Purpose

This is a **ground truth generation toolkit** for 3D occupancy prediction in autonomous driving. It runs foundation models (SAM3, Depth Anything 3, DINOv3, FeatUp, Metric3D, UniDepth, etc.) on camera images from **nuScenes** and **T4** datasets to produce per-image:

- **Depth maps** — metric depth in meters, shape `(H, W)` float32
- **Segmentation masks** — class indices 0–17, shape `(H, W)` uint8
- **Visual features** — model embeddings, shape `(C, H, W)` float32

These outputs serve as pseudo ground truth for training occupancy prediction networks such as GaussTR.

---

## Critical Rules

1. **Always use `./generate.sh` to run generators** — never call `python generators/xxx.py` directly. The shell script handles environment activation, PYTHONPATH, and GPU setup.

2. **Never modify prompt lists in isolation** — the canonical OCC3D prompt definitions live in `tools/gt_generators/generators/sam3.py` (`OCC3D_CATEGORIES`). All TRT variants (`sam3_trt.py`, `sam3_t4_trt.py`, `sam3_t4_trt_fast.py`) import from `sam3.py`. If you change prompts, change them in `sam3.py` only.

3. **Text prompt lists** for DINOtxt/text_prototypes are defined as `TEXT_PROMPTS_21` in `tools/constants.py` (canonical), with copies in `dinotxt.py` and `text_prototypes.py` (annotated with `# Canonical source: tools/constants.py :: TEXT_PROMPTS_21`). Keep them in sync.

4. **Color palettes and class names** are centralized in `tools/constants.py`. Import from there — do not redefine inline.

5. **Environment isolation**: Different generators need different Python environments (e.g., SAM3 env ≠ DA3 env ≠ UniDepth env). Environment paths are in `env_config.local.yaml` (not tracked by git).

6. **External repos are NOT submodules** — `anyup/`, `dinov3clip/`, and `trt-sam3/` are independent git repos sitting inside this directory. They are listed in `.gitignore` and not tracked by this repo's git.

7. **All generators support resume** — they skip already-processed files by default. Safe to re-run.

---

## Repository Structure

```
tools/
├── constants.py              # ★ Single source of truth for classes/colors/prompts
├── find_invalid_pngs.py      # Utility: validate PNG file integrity
│
├── gt_generators/            # ★ Core GT generation framework
│   ├── base_generator.py     # Base classes (BaseGenerator, FeatureGenerator, etc.)
│   ├── generate.py           # Python CLI: `python generate.py list`
│   ├── generate.sh           # Shell launcher: `./generate.sh sam3 --num_gpus 8`
│   ├── env_config.yaml       # Template for environment paths
│   ├── sam3_class_config.json # SAM3 class → prompts config (JSON)
│   ├── convert_npy_to_png.py # NPY→PNG lossless conversion (99.4% space saving)
│   ├── visualize_features.py # Feature comparison visualization
│   │
│   └── generators/           # One file per model, all inherit BaseGenerator
│       ├── sam3.py            # Canonical: OCC3D_CATEGORIES, ALL_PROMPTS, etc.
│       ├── sam3_trt.py        # Imports prompts from sam3.py
│       ├── sam3_t4.py         # Imports prompts from sam3.py
│       ├── sam3_t4_trt.py     # Imports prompts from sam3.py
│       ├── sam3_t4_trt_fast.py# Imports prompts from sam3.py
│       ├── da3.py, da3_t4.py, metric3d.py, unidepth.py, moge_depth.py
│       ├── featup.py, dinotxt.py, dinov3.py, dinov3clip.py
│       ├── priorda_t4.py      # Prior-DA with sparse LiDAR fusion
│       ├── grounded_sam2.py
│       └── text_prototypes.py
│
└── visualization_tools/      # Standalone visualization scripts
    ├── visualize_depth*.py    # Depth map visualizers
    ├── visualize_sam*.py      # Segmentation visualizers
    ├── visualize_occ.py       # 3D occupancy (Open3D/Mayavi)
    └── visualize_featup.py    # Feature map visualizer
```

---

## How to Run Generators

### nuScenes

```bash
cd tools/gt_generators

# Segmentation
./generate.sh sam3 --num_gpus 8 --confidence 0.3

# Depth
./generate.sh da3 --num_gpus 8 --single
./generate.sh metric3d --num_gpus 8
./generate.sh unidepth --num_gpus 8

# Features
./generate.sh featup --num_gpus 8
./generate.sh dinotxt --num_gpus 8 --text_sim_only

# Test with limited samples
./generate.sh metric3d --num_gpus 4 --max_images 100
```

### T4 Datasets

```bash
# Prior-DA depth (with sparse LiDAR prior)
./generate.sh priorda_t4 --ann_file /mnt/nvme2/T4_processed/t4_infos_val.pkl

# DA3 depth
./generate.sh da3_t4 --ann_file /mnt/nvme2/T4_processed/t4_infos_val.pkl

# SAM3 segmentation (fastest version)
./generate.sh sam3_t4_trt_fast --num_gpus 8 --batch_size 4 --num_workers 4

# SAM3 standard
./generate.sh sam3_t4 --num_gpus 8
```

### Common Options (all generators)

```
--num_gpus N         Number of GPUs (default: 8)
--max_images N       Limit processing (for testing)
--output_dir DIR     Override output directory
--no_skip_existing   Force reprocessing
--batch_size N       Batch size per GPU
```

---

## Adding a New Generator

1. Create `tools/gt_generators/generators/my_model.py`:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from base_generator import DepthGenerator, run_generator  # or FeatureGenerator, SegmentationGenerator

class MyModelGenerator(DepthGenerator):
    def __init__(self):
        super().__init__(
            name='MyModel',
            output_dir='/mnt/nvme0/data/nuscenes_mymodel',
            description='My model depth maps',
        )

    def load_model(self, gpu_id):
        model = ...  # Load on specific GPU
        device = torch.device(f'cuda:{gpu_id}')
        return model.to(device), device

    def process_image(self, model, device, image_path, **kwargs):
        img = Image.open(image_path).convert('RGB')
        depth = model.infer(img)
        return {'depth': depth}

if __name__ == '__main__':
    run_generator(MyModelGenerator)
```

2. Register in `generate.py` → `GENERATORS` dict.
3. Register in `generators/__init__.py` → `__getattr__` and `__all__`.
4. Add case in `generate.sh` → both `print_usage()` and `run_generator()`.
5. Add environment entry in `env_config.yaml`.

---

## Class Taxonomy Reference

### OCC3D 17-class (primary)

| ID | Class | ID | Class |
|----|-------|----|-------|
| 0 | others | 9 | trailer |
| 1 | barrier | 10 | truck |
| 2 | bicycle | 11 | driveable_surface |
| 3 | bus | 12 | other_flat |
| 4 | car | 13 | sidewalk |
| 5 | construction_vehicle | 14 | terrain |
| 6 | motorcycle | 15 | manmade |
| 7 | pedestrian | 16 | vegetation |
| 8 | traffic_cone | 17 | FREE (empty) |

### SAM3 18-class (includes sky)

Same as OCC3D but: class 0 = background, class 17 = sky.

---

## Data Paths (Machine-Specific)

| Path | Content |
|------|---------|
| `/mnt/nvme0/data/nuscenes/` | nuScenes raw images |
| `/mnt/nvme0/data/nuscenes_*` | nuScenes generated GT |
| `/mnt/nvme2/T4_datasets/` | T4 raw images |
| `/mnt/nvme2/T4_datasets_sam3/` | T4 SAM3 masks (old, .npy) |
| `/mnt/nvme3/T4_datasets_sam3/` | T4 SAM3 masks (new, .png) |
| `/mnt/nvme2/T4_datasets_da3_depth/` | T4 DA3 depth |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| CUDA OOM | Reduce `--batch_size 1` or `--num_gpus` |
| Environment not found | Edit `env_config.local.yaml` |
| Import error in generator | Use `./generate.sh` (auto-activates correct env) |
| Corrupted PNG files | Run `python tools/find_invalid_pngs.py <dir>` |
| Want to convert NPY→PNG | `python tools/gt_generators/convert_npy_to_png.py --source <dir>` |
| Resume interrupted job | Just re-run the same command (auto-skips existing) |
