"""
Feature/depth/segmentation generators for nuScenes dataset.

Each generator inherits from base_generator.BaseGenerator and implements
the specific model loading and processing logic.

Generators are imported lazily to avoid dependency issues when
running individual generators from different environments.
"""

__all__ = [
    'FeatUpGenerator',
    'DINOtxtGenerator',
    'DINOv3Generator',
    'GroundedSAM2Generator',
    'SAM3Generator',
    'SAM3T4Generator',
    'Metric3DGenerator',
    'DA3Generator',
    'UniDepthGenerator',
    'TextPrototypeGenerator',
    'MoGeGenerator',
]


def __getattr__(name):
    """Lazy import generators to avoid dependency issues."""
    if name == 'FeatUpGenerator':
        from .featup import FeatUpGenerator
        return FeatUpGenerator
    elif name == 'DINOtxtGenerator':
        from .dinotxt import DINOtxtGenerator
        return DINOtxtGenerator
    elif name == 'DINOv3Generator':
        from .dinov3 import DINOv3Generator
        return DINOv3Generator
    elif name == 'GroundedSAM2Generator':
        from .grounded_sam2 import GroundedSAM2Generator
        return GroundedSAM2Generator
    elif name == 'SAM3Generator':
        from .sam3 import SAM3Generator
        return SAM3Generator
    elif name == 'SAM3T4Generator':
        from .sam3_t4 import SAM3T4Generator
        return SAM3T4Generator
    elif name == 'Metric3DGenerator':
        from .metric3d import Metric3DGenerator
        return Metric3DGenerator
    elif name == 'DA3Generator':
        from .da3 import DA3Generator
        return DA3Generator
    elif name == 'UniDepthGenerator':
        from .unidepth import UniDepthGenerator
        return UniDepthGenerator
    elif name == 'TextPrototypeGenerator':
        from .text_prototypes import TextPrototypeGenerator
        return TextPrototypeGenerator
    elif name == 'MoGeGenerator':
        from .moge_depth import MoGeGenerator
        return MoGeGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
