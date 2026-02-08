"""
Ground Truth Generators for Occupancy Networks.

This package provides a unified framework for generating ground truth
data (features, depth, segmentation) from various foundation models.

Usage:
    # From command line (recommended)
    cd tools/gt_generators
    python generate.py featup --num_gpus 8

    # Or use shell launcher with environment management
    ./generate.sh da3 --num_gpus 8 --single
"""

from .base_generator import (
    BaseGenerator,
    FeatureGenerator,
    DepthGenerator,
    SegmentationGenerator,
    run_generator,
)

__all__ = [
    'BaseGenerator',
    'FeatureGenerator',
    'DepthGenerator',
    'SegmentationGenerator',
    'run_generator',
]
