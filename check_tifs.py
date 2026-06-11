import rasterio
import glob
import os

files = glob.glob(r'data/raw/unaligned/*.tif')
print(f"Found {len(files)} TIF files. Checking them now...")

for f in files:
    try:
        with rasterio.open(f) as src:
            data = src.read(1)
            print(f"[OK] {os.path.basename(f)} is fine.")
    except Exception as e:
        print(f"[CORRUPTED] {os.path.basename(f)} failed: {e}")
