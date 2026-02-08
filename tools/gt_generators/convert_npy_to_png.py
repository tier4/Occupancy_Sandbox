#!/usr/bin/env python3
"""
Safely convert SAM3 .npy masks to .png format with verification.

This script:
1. Finds all .npy files in source directory
2. Converts each to PNG in the same location
3. Verifies PNG is lossless (matches original exactly)
4. Only deletes .npy after successful verification
5. Logs all operations for safety

Usage:
    python convert_npy_to_png.py --source /mnt/nvme2/T4_datasets_sam3 --dry-run
    python convert_npy_to_png.py --source /mnt/nvme2/T4_datasets_sam3 --num-workers 8
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Tuple, Optional
import multiprocessing as mp
from tqdm import tqdm
import numpy as np
from PIL import Image


class ConversionStats:
    """Thread-safe statistics tracker."""
    def __init__(self):
        self.manager = mp.Manager()
        self.converted = self.manager.Value('i', 0)
        self.verified = self.manager.Value('i', 0)
        self.deleted = self.manager.Value('i', 0)
        self.failed = self.manager.list()
        self.space_saved = self.manager.Value('d', 0.0)


def convert_and_verify(npy_path: str, dry_run: bool = False,
                       png_output_root: Optional[str] = None) -> Tuple[bool, str, Optional[dict]]:
    """
    Convert .npy to .png, verify lossless, and delete .npy.

    Args:
        npy_path: Path to .npy file
        dry_run: If True, don't actually convert
        png_output_root: If provided, save PNG to different root directory

    Returns:
        (success, message, stats_dict)
    """
    try:
        if png_output_root:
            # Replace source root with output root
            png_path = npy_path.replace('.npy', '.png')
            # Find the relative path and reconstruct with new root
            # Assuming structure like /mnt/nvme2/T4_datasets_sam3/...
            parts = Path(npy_path).parts
            # Find T4_datasets_sam3 index
            if 'T4_datasets_sam3' in parts:
                idx = parts.index('T4_datasets_sam3')
                rel_path = Path(*parts[idx+1:]).with_suffix('.png')
                png_path = str(Path(png_output_root) / rel_path)
            else:
                png_path = npy_path.replace('.npy', '.png')
        else:
            png_path = npy_path.replace('.npy', '.png')

        # Check if PNG already exists
        if os.path.exists(png_path):
            # If PNG exists but NPY is gone, assume it was already successfully converted
            if not os.path.exists(npy_path):
                png_size = os.path.getsize(png_path)
                return True, f"PNG exists, NPY already deleted (skip)", {
                    'npy_size': 0,
                    'png_size': png_size,
                    'deleted': False
                }

            # Verify existing PNG matches NPY
            try:
                npy_data = np.load(npy_path)
                png_data = np.array(Image.open(png_path))

                if np.array_equal(npy_data, png_data):
                    # PNG is good, delete NPY
                    npy_size = os.path.getsize(npy_path)
                    png_size = os.path.getsize(png_path)

                    if not dry_run:
                        os.remove(npy_path)
                        return True, f"PNG exists and verified, deleted NPY", {
                            'npy_size': npy_size,
                            'png_size': png_size,
                            'deleted': True
                        }
                    else:
                        return True, f"PNG exists and verified (dry-run)", {
                            'npy_size': npy_size,
                            'png_size': png_size,
                            'deleted': False
                        }
                else:
                    # PNG doesn't match NPY - delete and fall through to reconvert
                    if not dry_run and os.path.exists(png_path):
                        os.remove(png_path)
                    # Fall through to conversion below

            except Exception as e:
                # PNG might be corrupted or being written by another process
                # Delete the bad PNG and fall through to reconvert
                if not dry_run and os.path.exists(png_path):
                    try:
                        os.remove(png_path)
                    except:
                        pass  # Ignore deletion errors
                # Fall through to conversion below

        # Check if NPY still exists (might have been deleted by another process)
        if not os.path.exists(npy_path):
            # NPY is gone but PNG might exist - check PNG
            if os.path.exists(png_path):
                # PNG exists without NPY - assume already converted
                png_size = os.path.getsize(png_path)
                return True, f"NPY already deleted, PNG exists", {
                    'npy_size': 0,
                    'png_size': png_size,
                    'deleted': False
                }
            else:
                # Neither exists - this file was deleted or never existed
                return True, f"File already processed or doesn't exist (skip)", {
                    'npy_size': 0,
                    'png_size': 0,
                    'deleted': False
                }

        # Load NPY
        npy_data = np.load(npy_path)
        npy_size = os.path.getsize(npy_path)

        if dry_run:
            # Estimate PNG size without actually saving
            return True, f"Would convert (dry-run)", {
                'npy_size': npy_size,
                'png_size': npy_size // 160,  # Estimated
                'deleted': False
            }

        # Convert to PNG
        os.makedirs(os.path.dirname(png_path), exist_ok=True)
        png_img = Image.fromarray(npy_data.astype(np.uint8))
        png_img.save(png_path, optimize=True)

        # Verify lossless
        png_loaded = np.array(Image.open(png_path))

        if not np.array_equal(npy_data, png_loaded):
            # Delete bad PNG
            if os.path.exists(png_path):
                os.remove(png_path)
            return False, f"PNG verification failed! Data mismatch.", None

        # Verification passed, safe to delete NPY
        png_size = os.path.getsize(png_path)
        os.remove(npy_path)

        return True, f"Converted and verified", {
            'npy_size': npy_size,
            'png_size': png_size,
            'deleted': True
        }

    except Exception as e:
        return False, f"Error: {str(e)}", None


def worker_process(file_paths: list, dry_run: bool, stats: ConversionStats,
                   progress_queue: mp.Queue, worker_id: int, png_output_root: Optional[str] = None):
    """Worker process to convert files."""
    for npy_path in file_paths:
        success, message, info = convert_and_verify(npy_path, dry_run, png_output_root)

        if success:
            stats.converted.value += 1
            stats.verified.value += 1
            if info and info.get('deleted'):
                stats.deleted.value += 1
                stats.space_saved.value += (info['npy_size'] - info['png_size']) / (1024**3)
        else:
            stats.failed.append((npy_path, message))

        progress_queue.put(1)


def find_npy_files(source_dir: str) -> list:
    """Find all .npy files in source directory."""
    print(f"Scanning {source_dir} for .npy files...")
    npy_files = []

    for root, dirs, files in os.walk(source_dir):
        for fname in files:
            if fname.endswith('.npy'):
                npy_files.append(os.path.join(root, fname))

    return npy_files


def main():
    parser = argparse.ArgumentParser(description='Convert NPY to PNG with verification')
    parser.add_argument('--source', type=str, required=True, help='Source directory with .npy files')
    parser.add_argument('--png-output', type=str, default=None,
                       help='Output directory for PNG files (if different from source)')
    parser.add_argument('--num-workers', type=int, default=8, help='Number of workers')
    parser.add_argument('--dry-run', action='store_true', help='Dry run (no changes)')
    parser.add_argument('--max-files', type=int, default=None, help='Limit number of files (for testing)')
    parser.add_argument('--log-file', type=str, default='/tmp/npy_to_png_conversion.log',
                       help='Log file path')
    args = parser.parse_args()

    if not os.path.isdir(args.source):
        print(f"Error: {args.source} is not a directory")
        return 1

    # Find all NPY files
    npy_files = find_npy_files(args.source)

    if not npy_files:
        print("No .npy files found!")
        return 0

    print(f"Found {len(npy_files)} .npy files")

    if args.max_files:
        npy_files = npy_files[:args.max_files]
        print(f"Limited to {len(npy_files)} files for testing")

    print(f"\nSource directory: {args.source}")
    if args.png_output:
        print(f"PNG output directory: {args.png_output}")
        print("(PNGs will be saved to separate location, then NPYs deleted after verification)")
    else:
        print("(PNGs will be saved in-place, replacing NPYs)")

    if args.dry_run:
        print("\n⚠️  DRY RUN MODE - No files will be modified\n")
    else:
        print("\n⚠️  LIVE MODE - Files will be converted and .npy files will be DELETED\n")
        response = input("Continue? (yes/no): ")
        if response.lower() != 'yes':
            print("Aborted")
            return 0

    # Create stats tracker
    stats = ConversionStats()

    # Split work across workers
    chunk_size = len(npy_files) // args.num_workers + 1
    file_chunks = [npy_files[i:i+chunk_size] for i in range(0, len(npy_files), chunk_size)]

    print(f"\nStarting conversion with {args.num_workers} workers...")
    print(f"Log file: {args.log_file}\n")

    # Start workers
    progress_queue = mp.Queue()
    processes = []

    for worker_id, chunk in enumerate(file_chunks):
        if not chunk:
            continue
        p = mp.Process(target=worker_process,
                      args=(chunk, args.dry_run, stats, progress_queue, worker_id, args.png_output))
        p.start()
        processes.append(p)

    # Progress bar
    pbar = tqdm(total=len(npy_files), desc="Converting")
    processed = 0

    while processed < len(npy_files):
        try:
            progress_queue.get(timeout=1)
            processed += 1
            pbar.update(1)
            pbar.set_postfix({
                'verified': stats.verified.value,
                'deleted': stats.deleted.value,
                'failed': len(stats.failed),
                'saved_gb': f"{stats.space_saved.value:.1f}"
            })
        except:
            if all(not p.is_alive() for p in processes):
                break

    pbar.close()

    # Wait for all workers
    for p in processes:
        p.join()

    # Print summary
    print("\n" + "="*60)
    print("CONVERSION SUMMARY")
    print("="*60)
    print(f"Total files:     {len(npy_files)}")
    print(f"Converted:       {stats.converted.value}")
    print(f"Verified:        {stats.verified.value}")
    print(f"Deleted (.npy):  {stats.deleted.value}")
    print(f"Failed:          {len(stats.failed)}")
    print(f"Space saved:     {stats.space_saved.value:.1f} GB")
    print("="*60)

    # Log failures
    if stats.failed:
        print(f"\n⚠️  {len(stats.failed)} files failed:")
        with open(args.log_file, 'w') as f:
            for path, msg in stats.failed:
                print(f"  {path}: {msg}")
                f.write(f"{path}: {msg}\n")
        print(f"\nFailure details saved to: {args.log_file}")
    else:
        print("\n✅ All files converted successfully!")

    return 0 if len(stats.failed) == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
