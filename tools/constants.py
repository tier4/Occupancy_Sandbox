"""
Shared constants for Occupancy Sandbox.

Defines canonical class taxonomies, color palettes, and prompt sets used
across all generators, visualization tools, and evaluation scripts.

Three class systems are provided:

    ┌─────────────────┬────────────────────────────────────────────────┐
    │  OCC3D_CLASSES  │  17 classes (0-16) + FREE_LABEL=17           │
    │                 │  Standard OCC3D / FlashOCC benchmark          │
    ├─────────────────┼────────────────────────────────────────────────┤
    │  SAM3_CLASSES   │  18 classes (0-17) incl. background & sky     │
    │                 │  Used by SAM3 segmentation generators         │
    ├─────────────────┼────────────────────────────────────────────────┤
    │  TEXT_PROMPTS   │  21 fine-grained text prompts for DINOtxt     │
    │                 │  Includes sub-categories (grass, wall, etc.)  │
    └─────────────────┴────────────────────────────────────────────────┘

Usage::

    from tools.constants import OCC3D_CLASSES, OCC3D_COLORS, SAM3_CLASSES
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# OCC3D benchmark classes (17 semantic + free label)
# Ref: https://github.com/Tsinghua-MARS-Lab/Occ3D
# ---------------------------------------------------------------------------

OCC3D_CLASSES: List[str] = [
    "others",                # 0  — catch-all / background
    "barrier",               # 1
    "bicycle",               # 2
    "bus",                   # 3
    "car",                   # 4
    "construction_vehicle",  # 5
    "motorcycle",            # 6
    "pedestrian",            # 7
    "traffic_cone",          # 8
    "trailer",               # 9
    "truck",                 # 10
    "driveable_surface",     # 11
    "other_flat",            # 12
    "sidewalk",              # 13
    "terrain",               # 14
    "manmade",               # 15
    "vegetation",            # 16
]

OCC3D_FREE_LABEL: int = 17
OCC3D_NUM_CLASSES: int = 17  # semantic classes (excl. free)

# RGBA palette aligned with OCC3D / FlashOCC convention (float32, 0-255 range).
OCC3D_COLORS_RGBA: np.ndarray = np.array(
    [
        [0, 0, 0, 255],          # 0: others
        [112, 128, 144, 255],    # 1: barrier
        [220, 20, 60, 255],      # 2: bicycle
        [255, 127, 80, 255],     # 3: bus
        [255, 158, 0, 255],      # 4: car
        [233, 150, 70, 255],     # 5: construction_vehicle
        [255, 61, 99, 255],      # 6: motorcycle
        [0, 0, 230, 255],        # 7: pedestrian
        [47, 79, 79, 255],       # 8: traffic_cone
        [255, 140, 0, 255],      # 9: trailer
        [255, 99, 71, 255],      # 10: truck
        [0, 207, 191, 255],      # 11: driveable_surface
        [175, 0, 75, 255],       # 12: other_flat
        [75, 0, 75, 255],        # 13: sidewalk
        [112, 180, 60, 255],     # 14: terrain
        [222, 184, 135, 255],    # 15: manmade
        [0, 175, 0, 255],        # 16: vegetation
    ],
    dtype=np.float32,
)

# RGB-only convenience view (uint8).
OCC3D_COLORS: np.ndarray = OCC3D_COLORS_RGBA[:, :3].astype(np.uint8)

# ---------------------------------------------------------------------------
# SAM3 segmentation classes (18 classes, 0=background, 17=sky)
# Used by: sam3.py, sam3_t4.py, sam3_trt.py, sam3_t4_trt_fast.py
# ---------------------------------------------------------------------------

SAM3_CLASSES: List[str] = [
    "background",            # 0
    "barrier",               # 1
    "bicycle",               # 2
    "bus",                   # 3
    "car",                   # 4
    "construction_vehicle",  # 5
    "motorcycle",            # 6
    "pedestrian",            # 7
    "traffic_cone",          # 8
    "trailer",               # 9
    "truck",                 # 10
    "driveable_surface",     # 11
    "other_flat",            # 12
    "sidewalk",              # 13
    "terrain",               # 14
    "manmade",               # 15
    "vegetation",            # 16
    "sky",                   # 17
]

SAM3_NUM_CLASSES: int = 18

SAM3_COLORS: np.ndarray = np.array(
    [
        [0, 0, 0],          # 0: background
        [220, 20, 60],      # 1: barrier
        [255, 127, 80],     # 2: bicycle
        [255, 158, 0],      # 3: bus
        [255, 99, 71],      # 4: car
        [233, 150, 70],     # 5: construction_vehicle
        [255, 61, 99],      # 6: motorcycle
        [220, 220, 0],      # 7: pedestrian
        [0, 207, 191],      # 8: traffic_cone
        [175, 0, 75],       # 9: trailer
        [255, 0, 0],        # 10: truck
        [128, 64, 128],     # 11: driveable_surface
        [244, 35, 232],     # 12: other_flat
        [196, 196, 196],    # 13: sidewalk
        [152, 251, 152],    # 14: terrain
        [70, 70, 70],       # 15: manmade
        [107, 142, 35],     # 16: vegetation
        [0, 130, 180],      # 17: sky
    ],
    dtype=np.uint8,
)

# Short display names for compact legends / tables.
SAM3_SHORT_NAMES: List[str] = [
    "bg", "barrier", "bike", "bus", "car", "crane",
    "moto", "ped", "cone", "trailer", "truck",
    "road", "flat", "walk", "terrain", "struct",
    "veg", "sky",
]

# ---------------------------------------------------------------------------
# SAM3 prompt configuration
# Maps class_id -> list of text prompts for open-vocabulary segmentation.
# Canonical source: sam3_class_config.json
# ---------------------------------------------------------------------------

SAM3_PROMPTS: Dict[int, Dict[str, object]] = {
    1:  {"name": "barrier",              "prompts": ["road barrier", "metal barrier", "concrete barrier", "plastic barrier", "guardrail", "jersey barrier", "bollard", "water barrier"]},
    2:  {"name": "bicycle",              "prompts": ["bicycle", "bike", "electric bicycle", "e-bike", "scooter"]},
    3:  {"name": "bus",                  "prompts": ["bus", "shuttle bus", "school bus", "double decker bus", "city bus", "tour bus"]},
    4:  {"name": "car",                  "prompts": ["car", "sedan", "SUV", "hatchback", "pickup truck", "taxi", "van", "minivan", "sports car", "jeep"]},
    5:  {"name": "construction_vehicle", "prompts": ["construction vehicle", "excavator", "bulldozer", "crane", "forklift", "cement mixer", "dump truck", "loader"]},
    6:  {"name": "motorcycle",           "prompts": ["motorcycle", "motorbike", "moped"]},
    7:  {"name": "pedestrian",           "prompts": ["person", "pedestrian", "human", "people", "man", "woman", "child", "cyclist"]},
    8:  {"name": "traffic_cone",         "prompts": ["traffic cone", "cone", "safety cone", "road cone", "delineator", "channelizer"]},
    9:  {"name": "trailer",              "prompts": ["trailer", "semi-trailer", "cargo trailer", "flatbed trailer", "box trailer"]},
    10: {"name": "truck",                "prompts": ["truck", "delivery truck", "box truck", "semi truck", "tanker truck", "fire truck", "garbage truck"]},
    11: {"name": "driveable_surface",    "prompts": ["road", "street", "highway", "asphalt road", "paved road", "road surface", "driving lane"]},
    12: {"name": "other_flat",           "prompts": ["flat ground", "parking lot", "plaza", "paved area"]},
    13: {"name": "sidewalk",             "prompts": ["sidewalk", "footpath", "pavement", "walkway", "curb"]},
    14: {"name": "terrain",              "prompts": ["terrain", "grass", "dirt", "gravel", "sand", "mud", "field", "lawn"]},
    15: {"name": "manmade",              "prompts": ["building", "wall", "fence", "house", "office building", "bridge", "tunnel", "pole", "sign", "traffic light", "street light"]},
    16: {"name": "vegetation",           "prompts": ["tree", "bush", "shrub", "hedge", "plant", "flower bed", "ivy"]},
    17: {"name": "sky",                  "prompts": ["sky", "cloud", "clear sky", "overcast sky"]},
}

# ---------------------------------------------------------------------------
# Text prompts for DINOtxt / text-prototype generators (21 prompts)
# Finer-grained than OCC3D/SAM3 classes — includes sub-categories.
# ---------------------------------------------------------------------------

TEXT_PROMPTS_21: List[str] = [
    "barrier", "bicycle", "bus", "car", "construction vehicle",
    "motorcycle", "person", "cone", "trailer", "truck",
    "road", "sidewalk", "terrain", "grass",
    "building", "wall", "fence", "pole", "sign",
    "vegetation", "sky",
]

# ---------------------------------------------------------------------------
# nuScenes camera names
# ---------------------------------------------------------------------------

NUSCENES_CAMERAS: List[str] = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

T4_CAMERAS: List[str] = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT_WIDE",
    "CAM_FRONT_RIGHT_WIDE",
    "CAM_FRONT_WIDE",
    "CAM_BACK_LEFT_WIDE",
    "CAM_BACK_RIGHT_WIDE",
    "CAM_TRAFFIC_LIGHT_FAR",
]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def colorize_mask(
    mask: np.ndarray,
    palette: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a label mask (H, W) to an RGB image (H, W, 3).

    Args:
        mask: Integer label array of shape ``(H, W)``.
        palette: Color lookup table of shape ``(N, 3)`` uint8.
            Defaults to :data:`SAM3_COLORS`.

    Returns:
        RGB image of shape ``(H, W, 3)`` uint8.
    """
    if palette is None:
        palette = SAM3_COLORS
    # Clip labels to valid range
    safe_mask = np.clip(mask, 0, len(palette) - 1)
    return palette[safe_mask]


def make_legend_patches(
    classes: List[str],
    colors: np.ndarray,
) -> list:
    """Create matplotlib legend patches for a class/color palette.

    Returns a list of ``matplotlib.patches.Patch`` objects suitable for
    ``fig.legend(handles=...)``.
    """
    import matplotlib.patches as mpatches

    return [
        mpatches.Patch(
            facecolor=tuple(c / 255.0 for c in colors[i]),
            label=f"{i}: {classes[i]}",
        )
        for i in range(len(classes))
    ]
