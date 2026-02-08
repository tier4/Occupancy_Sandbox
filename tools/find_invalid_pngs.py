import os
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

PNG_HEADER = b'\x89PNG\r\n\x1a\n'
PNG_IEND = b'IEND\xaeB`\x82'  # 8 bytes

def check_png(png_path):
    """Check PNG header + IEND tail - very fast (only reads 16 bytes)"""
    try:
        with open(png_path, 'rb') as f:
            # Check header
            if f.read(8) != PNG_HEADER:
                return str(png_path)
            # Check IEND at end
            f.seek(-8, 2)
            if not f.read(8).endswith(PNG_IEND):
                return str(png_path)
    except:
        return str(png_path)
    return None

def main():
    base_dir = Path("/mnt/nvme1/data/T4_datasets_priorda_depth")

    print("Collecting PNG files...")
    png_files = [str(p) for p in base_dir.rglob("*.png")]
    print(f"Found {len(png_files)} PNG files")

    num_workers = cpu_count()
    print(f"Using {num_workers} workers")

    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(check_png, png_files, chunksize=1000),
            total=len(png_files),
            desc="Checking PNG headers"
        ))

    invalid_files = [r for r in results if r is not None]
    print(f"\n=== Found {len(invalid_files)} invalid PNG files ===")
    for f in invalid_files:
        print(f"  {f}")

    with open("invalid_pngs.txt", "w") as f:
        for path in invalid_files:
            f.write(path + "\n")
    print("Saved to invalid_pngs.txt")

    if invalid_files:
        confirm = input(f"\nDelete {len(invalid_files)} invalid files? (yes/no): ")
        if confirm.lower() == "yes":
            for path in invalid_files:
                os.remove(path)
            print("Done!")

if __name__ == "__main__":
    main()
