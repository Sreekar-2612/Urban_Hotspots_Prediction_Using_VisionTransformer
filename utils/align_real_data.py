import os
import sys

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
from utils.data_io import align_rasters, save_geotiff

def main():
    raw_dir = "data/raw"
    unaligned_dir = os.path.join(raw_dir, "unaligned")
    
    if not os.path.exists(unaligned_dir):
        print(f"Please create the directory '{unaligned_dir}' and place your downloaded Gujarat GeoTIFF files there.")
        print("Required files:")
        print(" - band_green.tif")
        print(" - band_red.tif")
        print(" - band_nir.tif")
        print(" - band_swir1.tif")
        print(" - band_tir.tif")
        print(" - dem.tif")
        print(" - lulc.tif")
        print(" - population.tif")
        return

    # Use NIR band as reference because it's usually 30m resolution in Landsat 8
    ref_path = None
    for ext in [".tif", ".tiff", ".TIF", ".TIFF"]:
        p = os.path.join(unaligned_dir, "band_nir" + ext)
        if os.path.exists(p):
            ref_path = p
            break
            
    if ref_path is None:
        print(f"Error: Reference file 'band_nir' with valid extension (.tif, .tiff, .TIF, .TIFF) not found in '{unaligned_dir}'.")
        return

    # Find all raster files except the reference
    ref_filename = os.path.basename(ref_path)
    paths_to_align = [
        os.path.join(unaligned_dir, f) for f in os.listdir(unaligned_dir) 
        if f.lower().endswith(('.tif', '.tiff')) and f != ref_filename
    ]
    
    if not paths_to_align:
        print("No other .tif files found to align.")
        return

    print(f"Aligning {len(paths_to_align)} files to reference: {ref_path} ...")
    aligned_results = align_rasters(paths_to_align, ref_path, resampling="bilinear")

    print(f"Saving aligned files to '{raw_dir}' ...")
    # Save the reference file as well
    import shutil
    shutil.copy(ref_path, os.path.join(raw_dir, "band_nir.tif"))
    
    for path, (arr, meta) in zip(paths_to_align, aligned_results):
        filename = os.path.basename(path)
        out_path = os.path.join(raw_dir, filename)
        save_geotiff(arr, meta, out_path)
        print(f"Saved {filename}")

    print("Alignment complete! You can now run `python train.py --data real`")

if __name__ == "__main__":
    main()

