#!/bin/bash
#
# Unified Feature/Depth/Segmentation Generator Launch Script
#
# This script provides a unified interface for running various generators
# with the correct Python environment loaded from env_config.local.yaml
#
# Usage:
#   ./generate.sh <generator> [options]
#
# Setup:
#   1. Copy env_config.yaml to env_config.local.yaml
#   2. Edit env_config.local.yaml with your environment paths
#
# Examples:
#   ./generate.sh featup --num_gpus 8
#   ./generate.sh da3 --num_gpus 8 --single
#   ./generate.sh sam3 --num_gpus 4 --max_images 100
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Config file paths
CONFIG_LOCAL="${SCRIPT_DIR}/env_config.local.yaml"
CONFIG_DEFAULT="${SCRIPT_DIR}/env_config.yaml"

# Function to print usage
print_usage() {
    cat << EOF
Usage: $0 <generator> [options]

Generators:
  featup          - FeatUp CLIP features (data/nuscenes_featup)
  dinotxt         - DINOtxt features + text similarity (data/nuscenes_dinotxt)
  dinov3          - DINOv3 ViT-7B features (data/nuscenes_dinov3)
  dinov3clip      - DINOv3CLIP features (data/nuscenes_dinov3clip)
  grounded_sam2   - Grounded SAM2 segmentation (data/nuscenes_grounded_sam2)
  sam3            - SAM3 segmentation (data/nuscenes_sam3)
  sam3_trt        - SAM3 TensorRT-accelerated segmentation (data/nuscenes_sam3)
  sam3_t4         - SAM3 segmentation for T4 datasets (/mnt/nvme2/T4_datasets_sam3)
  sam3_t4_trt     - SAM3 TRT-accelerated for T4 datasets (/mnt/nvme3/T4_datasets_sam3)
  sam3_t4_trt_fast - SAM3 TRT FAST with batching & async I/O (recommended!)
  metric3d        - Metric3D depth maps (data/nuscenes_metric3d)
  da3             - DA3 depth maps (data/nuscenes_da3)
  da3_t4          - DA3 depth for T4 datasets (/mnt/nvme2/T4_datasets_da3_depth)
  priorda_t4      - Prior-DA depth for T4 datasets (sparse LiDAR prior)
  unidepth        - UniDepth V2 depth maps (data/nuscenes_unidepth)
  moge            - MoGe-2 ViT-L depth maps (data/nuscenes_moge)
  text_prototypes - Text embeddings (ckpts/text_proto_embeds_*.pth)

Common Options:
  --num_gpus N         Number of GPUs (default: 8)
  --max_images N       Process only first N images (for testing)
  --output_dir DIR     Output directory
  --no_skip_existing   Process all images, even if output exists
  --help               Show this help message

Setup:
  1. Copy env_config.yaml to env_config.local.yaml
  2. Edit env_config.local.yaml with your Python environment paths

Examples:
  $0 featup --num_gpus 8
  $0 dinotxt --num_gpus 8 --text_sim_only
  $0 da3 --num_gpus 8 --single
  $0 sam3 --num_gpus 4 --max_images 100
EOF
}

# Function to read env path from YAML config
get_env_from_config() {
    local generator="$1"
    local config_file=""

    # Use local config if exists, otherwise default
    if [[ -f "$CONFIG_LOCAL" ]]; then
        config_file="$CONFIG_LOCAL"
    elif [[ -f "$CONFIG_DEFAULT" ]]; then
        config_file="$CONFIG_DEFAULT"
        echo -e "${YELLOW}Warning: Using default config. Copy env_config.yaml to env_config.local.yaml and set your paths.${NC}" >&2
    else
        echo ""
        return
    fi

    # Parse YAML (simple grep-based, works for flat key: value)
    local env_path=$(grep "^${generator}:" "$config_file" | sed 's/^[^:]*:[[:space:]]*//' | sed 's/[[:space:]]*#.*//' | tr -d '"' | tr -d "'")
    echo "$env_path"
}

# Function to get Python executable for environment
get_python_for_env() {
    local env_path="$1"

    # Empty means use current python
    if [[ -z "$env_path" ]]; then
        echo "python"
        return
    fi

    # Check if it's a path (contains /)
    if [[ "$env_path" == *"/"* ]]; then
        # It's a venv path - use its Python directly
        if [[ -f "${env_path}/bin/python" ]]; then
            echo "${env_path}/bin/python"
        else
            echo -e "${RED}Error: Python not found in ${env_path}${NC}" >&2
            exit 1
        fi
    else
        # It's a conda env name
        local conda_prefix=""

        # Initialize conda if needed
        if [[ -z "$CONDA_EXE" ]]; then
            for conda_path in ~/anaconda3 ~/miniconda3 ~/miniforge3 /opt/conda; do
                if [[ -f "${conda_path}/etc/profile.d/conda.sh" ]]; then
                    source "${conda_path}/etc/profile.d/conda.sh"
                    break
                fi
            done
        fi

        if [[ -n "$CONDA_EXE" ]]; then
            conda_prefix="$(dirname "$(dirname "$CONDA_EXE")")/envs/${env_path}"
            if [[ -f "${conda_prefix}/bin/python" ]]; then
                echo "${conda_prefix}/bin/python"
                return
            fi
        fi

        echo -e "${RED}Error: Could not find conda env '${env_path}'${NC}" >&2
        exit 1
    fi
}

# Function to run generator
run_generator() {
    local generator="$1"
    shift
    local args="$@"

    # Get environment path from config
    local env_path=$(get_env_from_config "$generator")
    local python_exe=$(get_python_for_env "$env_path")

    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}Generator: ${generator}${NC}"
    echo -e "${BLUE}Python: ${python_exe}${NC}"
    echo -e "${GREEN}Arguments: ${args}${NC}"
    echo -e "${GREEN}========================================${NC}"

    # Change to script dir and set PYTHONPATH
    cd "${SCRIPT_DIR}"
    export PYTHONPATH="${SCRIPT_DIR}:${PROJECT_ROOT}:${PYTHONPATH}"

    # Map generator to script
    local script=""
    case "$generator" in
        featup)         script="generators/featup.py" ;;
        dinotxt)        script="generators/dinotxt.py" ;;
        dinov3)         script="generators/dinov3.py" ;;
        dinov3clip)     script="generators/dinov3clip.py" ;;
        grounded_sam2)  script="generators/grounded_sam2.py" ;;
        sam3)           script="generators/sam3.py" ;;
        sam3_trt)       script="generators/sam3_trt.py" ;;
        sam3_t4)        script="generators/sam3_t4.py" ;;
        sam3_t4_trt)    script="generators/sam3_t4_trt.py" ;;
        sam3_t4_trt_fast) script="generators/sam3_t4_trt_fast.py" ;;
        metric3d)       script="generators/metric3d.py" ;;
        da3)            script="generators/da3.py" ;;
        da3_t4)         script="generators/da3_t4.py" ;;
        priorda_t4)     script="generators/priorda_t4.py" ;;
        unidepth)       script="generators/unidepth.py" ;;
        moge)           script="generators/moge_depth.py" ;;
        text_prototypes) script="generators/text_prototypes.py" ;;
        *)
            echo -e "${RED}Error: Unknown generator '${generator}'${NC}"
            print_usage
            exit 1
            ;;
    esac

    $python_exe "${SCRIPT_DIR}/${script}" $args
}

# Main entry point
main() {
    if [[ $# -eq 0 ]] || [[ "$1" == "--help" ]] || [[ "$1" == "-h" ]]; then
        print_usage
        exit 0
    fi

    local generator="$1"
    shift

    # Validate generator name
    case "$generator" in
        featup|dinotxt|dinov3|dinov3clip|grounded_sam2|sam3|sam3_trt|sam3_t4|sam3_t4_trt|sam3_t4_trt_fast|metric3d|da3|da3_t4|priorda_t4|unidepth|moge|text_prototypes)
            run_generator "$generator" "$@"
            ;;
        *)
            echo -e "${RED}Error: Unknown generator '${generator}'${NC}"
            echo ""
            print_usage
            exit 1
            ;;
    esac

    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}Completed!${NC}"
    echo -e "${GREEN}========================================${NC}"
}

main "$@"
