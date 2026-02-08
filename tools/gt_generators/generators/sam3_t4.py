#!/usr/bin/env python
"""
SAM3 segmentation generator for T4 datasets.

Input structure:
    /mnt/nvme2/T4_datasets/{date}/dag_local_rosbag.../t4_datasets/{scene_name}/data/{CAM}/{NNNNN}.jpg

Output structure:
    Old (nvme2): /mnt/nvme2/T4_datasets_sam3/{scene_name}/{CAM}/{NNNNN}.npy  (check existing, 5MB/file)
    New (nvme3): /mnt/nvme3/T4_datasets_sam3/{scene_name}/{CAM}/{NNNNN}.png  (new results, ~32KB/file)

Scene name from annotation/scene.json (unique rosbag identifier):
    chunk_119_24dbb0c7-2ec1-422b-9558-e331ecc246a7_2025-08-13-16-47-41_p0900_1

Mapping:
    /mnt/nvme3/T4_datasets_sam3/path_mapping.json

Usage:
    ./generate.sh sam3_t4 --num_gpus 8
    ./generate.sh sam3_t4 --num_gpus 8 --max_images 100
    ./generate.sh sam3_t4 --num_gpus 8 --cameras CAM_FRONT
"""

import os
import os.path as osp
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from PIL import Image

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, '/mnt/nvme0/GaussTR_old/model_zoos/sam3_test/sam3')

from base_generator import SegmentationGenerator, run_generator

from generators.sam3 import (
    OptimizedSam3Processor,
    ALL_PROMPTS,
    PROMPT_TO_CLASS,
    NUM_PROMPTS,
    NUM_CLASSES,
)

T4_INPUT_ROOT = '/mnt/nvme2/T4_datasets'
T4_OUTPUT_ROOT_OLD = '/mnt/nvme2/T4_datasets_sam3'  # Check existing results here
T4_OUTPUT_ROOT_NEW = '/mnt/nvme3/T4_datasets_sam3'  # Save new results here
SAM3_MODEL_PATH = '/mnt/nvme0/GaussTR_old/model_zoos/sam3_test/sam3_models/sam3.pt'


class SAM3T4Generator(SegmentationGenerator):
    """SAM3 segmentation for T4 datasets."""

    DEFAULT_IMAGE_DIR = T4_INPUT_ROOT
    DEFAULT_NUM_GPUS = 8

    def __init__(self):
        super().__init__(
            name='SAM3-T4',
            output_dir=T4_OUTPUT_ROOT_NEW,  # New results go to nvme3
            description='Generate SAM3 segmentation for T4 datasets'
        )
        self.path_mapping = {}

    def add_arguments(self, parser):
        parser.add_argument('--model_path', type=str, default=SAM3_MODEL_PATH)
        parser.add_argument('--confidence', type=float, default=0.3)
        parser.add_argument('--cameras', type=str, nargs='+', default=None,
                           help='Cameras to process (default: all)')

    def collect_image_paths(
        self,
        image_dir: str,
        output_dir: str,
        skip_existing: bool = True,
        camera_filter: Optional[List[str]] = None,
    ) -> List[str]:
        """Collect T4 image paths using scene.json for unique rosbag IDs.

        Checks both nvme2 (old) and nvme3 (new) output directories:
        - If result exists in nvme2: skip (already processed)
        - If result exists in nvme3: skip (already processed)
        - Otherwise: process and save to nvme3
        """
        print(f"Scanning {image_dir}...")
        print(f"Checking existing results in: {T4_OUTPUT_ROOT_OLD}")
        print(f"New results will be saved to: {output_dir}")

        all_paths = []
        self.path_mapping = {}

        # First pass: find all t4_dataset directories with scene.json
        scene_dirs = {}  # scene_name -> dataset_root
        for root, dirs, files in os.walk(image_dir):
            if 'annotation' in dirs:
                scene_json = osp.join(root, 'annotation', 'scene.json')
                if osp.exists(scene_json):
                    try:
                        with open(scene_json) as f:
                            data = json.load(f)
                            if data and len(data) > 0:
                                scene_name = data[0].get('name')
                                if scene_name:
                                    scene_dirs[root] = scene_name
                    except:
                        pass

        print(f"Found {len(scene_dirs)} T4 datasets with scene.json")

        # Second pass: collect images from each dataset
        skipped_nvme2 = 0
        skipped_nvme3 = 0

        for dataset_root, scene_name in scene_dirs.items():
            data_dir = osp.join(dataset_root, 'data')
            if not osp.isdir(data_dir):
                continue

            for cam_name in os.listdir(data_dir):
                cam_path = osp.join(data_dir, cam_name)
                if not osp.isdir(cam_path) or not cam_name.startswith('CAM_'):
                    continue

                if camera_filter and cam_name not in camera_filter:
                    continue

                for fname in os.listdir(cam_path):
                    if not fname.endswith(('.jpg', '.png', '.jpeg')):
                        continue

                    input_path = osp.join(cam_path, fname)
                    stem = Path(fname).stem

                    # Check if already processed in nvme2 (old output dir, .npy format)
                    output_path_old_npy = osp.join(T4_OUTPUT_ROOT_OLD, scene_name, cam_name, f'{stem}.npy')
                    if skip_existing and osp.exists(output_path_old_npy):
                        skipped_nvme2 += 1
                        continue

                    # New output goes to nvme3 with PNG format (~160x smaller)
                    output_path_new = osp.join(output_dir, scene_name, cam_name, f'{stem}.png')

                    # Check if already processed in nvme3 (new output dir, .png format)
                    if skip_existing and osp.exists(output_path_new):
                        skipped_nvme3 += 1
                        continue

                    self.path_mapping[input_path] = {
                        'output': output_path_new,
                        'scene': scene_name,
                        'camera': cam_name,
                        'frame': stem,
                    }
                    all_paths.append(input_path)

        total_found = len(all_paths) + skipped_nvme2 + skipped_nvme3
        scenes = set(v['scene'] for v in self.path_mapping.values())
        cameras = set(v['camera'] for v in self.path_mapping.values())

        print(f"Found {total_found} total images, {len(scenes)} scenes, cameras: {sorted(cameras)}")
        print(f"Skipped {skipped_nvme2} existing in nvme2 (old)")
        print(f"Skipped {skipped_nvme3} existing in nvme3 (new)")
        print(f"Remaining to process: {len(all_paths)}")

        return all_paths

    def save_results(self, results: Dict[str, Any], image_path: str, output_dir: str):
        output_path = self.path_mapping[image_path]['output']
        os.makedirs(osp.dirname(output_path), exist_ok=True)
        if results.get('mask') is not None:
            # Save as PNG for ~160x compression (5MB -> 32KB)
            mask_img = Image.fromarray(results['mask'].astype(np.uint8))
            mask_img.save(output_path, optimize=True)

    def load_model(self, gpu_id: int) -> Tuple[Any, torch.device]:
        from sam3.model_builder import build_sam3_image_model

        device = torch.device(f'cuda:{gpu_id}')
        torch.cuda.set_device(gpu_id)

        print(f"[GPU {gpu_id}] Loading SAM3...")
        if osp.exists(SAM3_MODEL_PATH):
            model = build_sam3_image_model(device='cpu', eval_mode=True,
                                           checkpoint_path=SAM3_MODEL_PATH, load_from_HF=False)
        else:
            model = build_sam3_image_model(device='cpu', eval_mode=True, load_from_HF=True)

        model = model.to(device).eval()

        processor = OptimizedSam3Processor(
            model=model, all_prompts=ALL_PROMPTS, prompt_to_class=PROMPT_TO_CLASS,
            device=str(device), confidence_threshold=0.3
        )
        print(f"[GPU {gpu_id}] Ready ({NUM_PROMPTS} prompts, {NUM_CLASSES} classes)")
        return processor, device

    def process_image(self, model: Any, device: torch.device, image_path: str,
                      confidence: float = 0.3, **kwargs) -> Dict[str, Any]:
        image = Image.open(image_path).convert('RGB')
        mask = model.process_image(image, confidence_threshold=confidence)
        return {'mask': mask}

    def get_worker_kwargs(self, args) -> Dict[str, Any]:
        return {'confidence': getattr(args, 'confidence', 0.3)}

    def run(self, args=None):
        import torch.multiprocessing as mp
        from tqdm import tqdm

        if args is None:
            parser = self.create_parser()
            args = parser.parse_args()

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        camera_filter = getattr(args, 'cameras', None)
        skip_existing = not args.no_skip_existing

        image_paths = self.collect_image_paths(
            args.image_dir, str(output_dir), skip_existing, camera_filter
        )

        if not image_paths:
            print("All done!")
            return

        # Save mapping
        mapping_file = output_dir / 'path_mapping.json'
        with open(mapping_file, 'w') as f:
            json.dump(self.path_mapping, f)
        print(f"Mapping: {mapping_file}")

        if args.max_images:
            image_paths = image_paths[:args.max_images]
            print(f"Limited to {args.max_images} images")

        num_gpus = min(args.num_gpus, torch.cuda.device_count())
        print(f"\n{'='*60}\n{self.name}: {len(image_paths)} images, {num_gpus} GPUs\n{'='*60}")

        gpu_assignments = self.split_across_gpus(image_paths, num_gpus)
        for i, p in enumerate(gpu_assignments):
            print(f"GPU {i}: {len(p)} images")

        extra_kwargs = self.get_worker_kwargs(args)
        progress_queue = mp.Queue()
        processes = []

        for gpu_id in range(num_gpus):
            p = mp.Process(target=self.worker_process,
                          args=(gpu_id, gpu_assignments[gpu_id], str(output_dir), progress_queue),
                          kwargs=extra_kwargs)
            p.start()
            processes.append(p)

        pbar = tqdm(total=len(image_paths), desc="Processing")
        processed = 0
        while processed < len(image_paths):
            try:
                processed += progress_queue.get(timeout=1)
                pbar.update(1)
            except:
                if all(not p.is_alive() for p in processes):
                    break
        pbar.close()

        for p in processes:
            p.join()

        print(f"\nDone! {processed} images -> {output_dir}")


if __name__ == '__main__':
    run_generator(SAM3T4Generator)
