"""
utils/data_io.py
================
GeoTIFF I/O, raster alignment, and normalization utilities.

Functions
---------
load_geotiff(path)                   – Load a single-band or multi-band GeoTIFF
save_geotiff(array, meta, path)      – Write array to GeoTIFF with spatial metadata
align_rasters(paths, ref_path)       – Reproject and clip all rasters to a reference grid
normalize_band(band)                 – Min-max normalize to [0, 1]
stack_bands(band_dict)               – Stack ordered bands into a (C, H, W) numpy array
"""

import os
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    print("[WARN] rasterio not found. GeoTIFF I/O will use NumPy fallback (.npy files).")


# ?????????????????????????????????????????????
#  GeoTIFF Loading
# ?????????????????????????????????????????????

def load_geotiff(path: str, band: int = 1) -> Tuple[np.ndarray, Optional[dict]]:
    """
    Load a single band from a GeoTIFF file.

    Parameters
    ----------
    path : str
        Path to the GeoTIFF file.
    band : int
        1-indexed band number to read (default = 1).

    Returns
    -------
    array : np.ndarray  shape (H, W), dtype float32
        The raster band as a 2-D float32 array. NoData values -> NaN.
    meta : dict or None
        Rasterio metadata dict (CRS, transform, shape, etc.).
        None when rasterio is unavailable and a .npy fallback is used.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raster not found: {path}")

    if RASTERIO_AVAILABLE and path.lower().endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            data = src.read(band).astype(np.float32)
            nodata = src.nodata
            meta = src.meta.copy()
        if nodata is not None:
            data[data == nodata] = np.nan
        return data, meta

    # NumPy fallback (.npy)
    data = np.load(path).astype(np.float32)
    if data.ndim == 3:
        data = data[band - 1]   # select band
    return data, None


def load_multiband_geotiff(path: str) -> Tuple[np.ndarray, Optional[dict]]:
    """
    Load all bands from a multi-band GeoTIFF.

    Returns
    -------
    array : np.ndarray  shape (B, H, W)
    meta  : dict or None
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raster not found: {path}")

    if RASTERIO_AVAILABLE and path.lower().endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)
            nodata = src.nodata
            meta = src.meta.copy()
        if nodata is not None:
            data[data == nodata] = np.nan
        return data, meta

    data = np.load(path).astype(np.float32)
    if data.ndim == 2:
        data = data[np.newaxis]
    return data, None


# ?????????????????????????????????????????????
#  GeoTIFF Saving
# ?????????????????????????????????????????????

def save_geotiff(
    array: np.ndarray,
    meta: Optional[dict],
    path: str,
) -> None:
    """
    Write a 2-D (H, W) or 3-D (B, H, W) array to a GeoTIFF.

    If rasterio is unavailable, saves as a .npy file at the given path.

    Parameters
    ----------
    array : np.ndarray   (H, W) or (B, H, W)
    meta  : dict or None  Rasterio metadata (can be None for .npy fallback)
    path  : str           Output file path (.tif or .npy)
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    if array.ndim == 2:
        array = array[np.newaxis]   # -> (1, H, W)

    if RASTERIO_AVAILABLE and path.lower().endswith((".tif", ".tiff")):
        if meta is None:
            # Construct minimal metadata
            meta = {
                "driver": "GTiff",
                "dtype":  "float32",
                "width":  array.shape[2],
                "height": array.shape[1],
                "count":  array.shape[0],
            }
        else:
            meta = meta.copy()
            meta.update({"count": array.shape[0], "dtype": "float32"})

        with rasterio.open(path, "w", **meta) as dst:
            dst.write(array.astype(np.float32))
        return

    # NumPy fallback
    npy_path = os.path.splitext(path)[0] + ".npy"
    np.save(npy_path, array.astype(np.float32))
    print(f"[data_io] Saved as NumPy array: {npy_path}")


# ?????????????????????????????????????????????
#  Raster Alignment
# ?????????????????????????????????????????????

def align_rasters(
    paths: List[str],
    ref_path: str,
    resampling: str = "bilinear",
) -> List[Tuple[np.ndarray, dict]]:
    """
    Reproject and clip all rasters to match the reference raster's
    CRS, resolution, and extent.

    Parameters
    ----------
    paths       : list of file paths to align
    ref_path    : reference raster (defines target grid)
    resampling  : resampling method ('nearest', 'bilinear', 'cubic')

    Returns
    -------
    List of (array, meta) tuples aligned to the reference grid.
    """
    if not RASTERIO_AVAILABLE:
        # Without rasterio: just load and resize to match ref shape
        ref_arr, ref_meta = load_geotiff(ref_path)
        results = []
        for p in paths:
            arr, meta = load_geotiff(p)
            if arr.shape != ref_arr.shape:
                import cv2
                arr = cv2.resize(arr, (ref_arr.shape[1], ref_arr.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)
            results.append((arr, meta))
        return results

    resamp_map = {
        "nearest":  Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic":    Resampling.cubic,
    }
    resamp = resamp_map.get(resampling, Resampling.bilinear)

    with rasterio.open(ref_path) as ref:
        ref_crs       = ref.crs
        ref_transform = ref.transform
        ref_width     = ref.width
        ref_height    = ref.height
        ref_meta      = ref.meta.copy()

    aligned = []
    for path in paths:
        with rasterio.open(path) as src:
            # Calculate the transform for reprojecting
            transform, width, height = calculate_default_transform(
                src.crs, ref_crs, src.width, src.height, *src.bounds
            )
            out_meta = src.meta.copy()
            out_meta.update({
                "crs":       ref_crs,
                "transform": ref_transform,
                "width":     ref_width,
                "height":    ref_height,
                "dtype":     "float32",
            })
            out_array = np.empty((src.count, ref_height, ref_width), dtype=np.float32)
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=out_array[i - 1],
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=resamp,
                )
        aligned.append((out_array.squeeze(), out_meta))

    return aligned


# ?????????????????????????????????????????????
#  Normalization
# ?????????????????????????????????????????????

def normalize_band(band: np.ndarray, vmin: float = None, vmax: float = None) -> np.ndarray:
    """
    Min-Max normalize a 2-D band to [0, 1].

    NaN values are preserved. Optionally specify clip bounds (vmin, vmax)
    to handle outliers before normalization.

    Parameters
    ----------
    band : np.ndarray  (H, W)
    vmin : float, optional  Lower clip bound (uses array min if None)
    vmax : float, optional  Upper clip bound (uses array max if None)

    Returns
    -------
    normalized : np.ndarray  (H, W), float32, in [0, 1]
    """
    band = band.astype(np.float32)
    v_min = vmin if vmin is not None else float(np.nanmin(band))
    v_max = vmax if vmax is not None else float(np.nanmax(band))
    denom = v_max - v_min
    if denom < 1e-8:
        return np.zeros_like(band)
    return np.clip((band - v_min) / denom, 0.0, 1.0)


# ?????????????????????????????????????????????
#  Band Stacking
# ?????????????????????????????????????????????

def stack_bands(band_dict: Dict[str, np.ndarray], channel_order: List[str]) -> np.ndarray:
    """
    Stack named bands into a (C, H, W) array following `channel_order`.

    Parameters
    ----------
    band_dict     : dict mapping channel name -> (H, W) array
    channel_order : list of channel names in desired order

    Returns
    -------
    stack : np.ndarray  (C, H, W), float32
    """
    channels = []
    for name in channel_order:
        if name not in band_dict:
            raise KeyError(f"Channel '{name}' not found in band_dict.")
        ch = band_dict[name].astype(np.float32)
        if ch.ndim != 2:
            raise ValueError(f"Channel '{name}' must be 2-D, got shape {ch.shape}")
        channels.append(ch)
    return np.stack(channels, axis=0)   # (C, H, W)
