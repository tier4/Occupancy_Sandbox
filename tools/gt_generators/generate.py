#!/usr/bin/env python
"""
Unified Feature/Depth/Segmentation Generator CLI.

This script provides a Python-based interface for running various generators.
For environment-aware launching, use generate.sh instead.

Usage:
    python generate.py <generator> [options]

Examples:
    python generate.py featup --num_gpus 8
    python generate.py dinotxt --num_gpus 8 --text_sim_only
    python generate.py da3 --num_gpus 8 --single
"""

import sys
import argparse
from pathlib import Path

# Available generators and their classes
GENERATORS = {
    'featup': ('generators.featup', 'FeatUpGenerator'),
    'dinotxt': ('generators.dinotxt', 'DINOtxtGenerator'),
    'dinov3': ('generators.dinov3', 'DINOv3Generator'),
    'grounded_sam2': ('generators.grounded_sam2', 'GroundedSAM2Generator'),
    'sam3': ('generators.sam3', 'SAM3Generator'),
    'metric3d': ('generators.metric3d', 'Metric3DGenerator'),
    'da3': ('generators.da3', 'DA3Generator'),
    'unidepth': ('generators.unidepth', 'UniDepthGenerator'),
    'moge': ('generators.moge_depth', 'MoGeGenerator'),
    'text_prototypes': ('generators.text_prototypes', 'TextPrototypeGenerator'),
}


def print_available_generators():
    """Print list of available generators."""
    print("\nAvailable generators:")
    print("=" * 60)
    descriptions = {
        'featup': 'FeatUp CLIP features (512, 27, 48)',
        'dinotxt': 'DINOtxt features + text similarity maps',
        'dinov3': 'DINOv3 ViT-7B features',
        'grounded_sam2': 'Grounded SAM2 segmentation masks',
        'sam3': 'SAM3 segmentation masks',
        'metric3d': 'Metric3D depth maps',
        'da3': 'DA3 (Depth Anything 3) depth maps',
        'unidepth': 'UniDepth V2 depth maps',
        'moge': 'MoGe-2 ViT-L depth maps (Microsoft)',
        'text_prototypes': 'Text prototype embeddings',
    }
    for name, desc in descriptions.items():
        print(f"  {name:18s} - {desc}")
    print("=" * 60)
    print("\nUse: python generate.py <generator> --help for generator-specific options")


def main():
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)

    if len(sys.argv) < 2 or sys.argv[1] in ('--help', '-h', 'help'):
        print("Unified Feature/Depth/Segmentation Generator")
        print_available_generators()
        print("\nUsage: python generate.py <generator> [options]")
        print("\nExamples:")
        print("  python generate.py featup --num_gpus 8")
        print("  python generate.py dinotxt --num_gpus 8 --text_sim_only")
        print("  python generate.py da3 --num_gpus 8 --single")
        return

    generator_name = sys.argv[1]

    if generator_name == 'list':
        print_available_generators()
        return

    if generator_name not in GENERATORS:
        print(f"Error: Unknown generator '{generator_name}'")
        print_available_generators()
        sys.exit(1)

    # Import and run the generator
    module_name, class_name = GENERATORS[generator_name]

    # Remove generator name from argv so argparse in each generator works correctly
    sys.argv = [sys.argv[0]] + sys.argv[2:]

    try:
        # Import the module dynamically
        import importlib
        module = importlib.import_module(module_name)
        generator_class = getattr(module, class_name)

        # Create and run
        generator = generator_class()

        # Check if it has standard run() or needs special handling
        if hasattr(generator, 'create_parser'):
            # Standard BaseGenerator subclass
            generator.run()
        elif hasattr(generator, 'run'):
            # Custom generator (Metric3D, DA3, UniDepth)
            # Parse args using main() from the module
            if hasattr(module, 'main'):
                module.main()
            else:
                generator.run()
        else:
            print(f"Error: Generator {class_name} does not have a run() method")
            sys.exit(1)

    except ImportError as e:
        print(f"Error importing {generator_name}: {e}")
        print("\nMake sure the required dependencies are installed.")
        print("Some generators require specific Python environments:")
        print("  - dinotxt, dinov3, text_prototypes: DINOv3 environment")
        print("  - da3: DA3 environment")
        print("  - unidepth: UniDepth environment")
        print("  - sam3: SAM3 environment")
        print("\nConsider using generate.sh which handles environments automatically.")
        sys.exit(1)
    except Exception as e:
        print(f"Error running {generator_name}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
