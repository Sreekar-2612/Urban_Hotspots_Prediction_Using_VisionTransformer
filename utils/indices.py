"""
utils/indices.py
================
Remote sensing spectral indices computed from Landsat 8 band reflectances.

All indices follow USGS standard formulas.  Division-by-zero is avoided
by adding a small epsilon (1e-8) to every denominator.

Functions
---------
compute_ndvi(nir, red)           – Normalized Difference Vegetation Index
compute_ndbi(swir1, nir)         – Normalized Difference Built-up Index
compute_ndwi(green, nir)         – Normalized Difference Water Index
compute_ndmi(nir, swir1)         – Normalized Difference Moisture Index
compute_all_indices(band_dict)   – Compute all four indices at once
"""

import numpy as np
from typing import Dict

_EPS = 1e-8   # epsilon for numerical stability


# ?????????????????????????????????????????????
#  NDVI – Normalized Difference Vegetation Index
# ?????????????????????????????????????????????

def compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """
    NDVI = (NIR - RED) / (NIR + RED)

    Range: [-1, +1]
      • Dense vegetation  ->  high positive values (0.5–1.0)
      • Bare soil / urban ->  near zero or slightly negative

    Parameters
    ----------
    nir : np.ndarray  (H, W)  Near-Infrared band (Band 4 in Landsat 8)
    red : np.ndarray  (H, W)  Red band           (Band 3 in Landsat 8)

    Returns
    -------
    ndvi : np.ndarray  (H, W), float32
    """
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    ndvi = (nir - red) / (nir + red + _EPS)
    return np.clip(ndvi, -1.0, 1.0)


# ?????????????????????????????????????????????
#  NDBI – Normalized Difference Built-up Index
# ?????????????????????????????????????????????

def compute_ndbi(swir1: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)

    Range: [-1, +1]
      • Urban / built-up surfaces  ->  positive values
      • Vegetation                 ->  negative values

    Parameters
    ----------
    swir1 : np.ndarray  (H, W)  Short-Wave Infrared 1 (Band 5 in Landsat 8)
    nir   : np.ndarray  (H, W)  Near-Infrared         (Band 4 in Landsat 8)

    Returns
    -------
    ndbi : np.ndarray  (H, W), float32
    """
    swir1 = swir1.astype(np.float32)
    nir   = nir.astype(np.float32)
    ndbi  = (swir1 - nir) / (swir1 + nir + _EPS)
    return np.clip(ndbi, -1.0, 1.0)


# ?????????????????????????????????????????????
#  NDWI – Normalized Difference Water Index
# ?????????????????????????????????????????????

def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    NDWI = (GREEN - NIR) / (GREEN + NIR)

    Range: [-1, +1]
      • Open water bodies  ->  positive values (> 0.3)
      • Dry land / urban   ->  negative values

    Parameters
    ----------
    green : np.ndarray  (H, W)  Green band     (Band 2 in Landsat 8)
    nir   : np.ndarray  (H, W)  Near-Infrared  (Band 4 in Landsat 8)

    Returns
    -------
    ndwi : np.ndarray  (H, W), float32
    """
    green = green.astype(np.float32)
    nir   = nir.astype(np.float32)
    ndwi  = (green - nir) / (green + nir + _EPS)
    return np.clip(ndwi, -1.0, 1.0)


# ?????????????????????????????????????????????
#  NDMI – Normalized Difference Moisture Index
# ?????????????????????????????????????????????

def compute_ndmi(nir: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    """
    NDMI = (NIR - SWIR1) / (NIR + SWIR1)

    Range: [-1, +1]
      • High moisture / lush vegetation  ->  positive values
      • Dry, stressed, or urban areas    ->  negative values

    Note: NDMI is mathematically the negative of NDBI.

    Parameters
    ----------
    nir   : np.ndarray  (H, W)  Near-Infrared         (Band 4 in Landsat 8)
    swir1 : np.ndarray  (H, W)  Short-Wave Infrared 1 (Band 5 in Landsat 8)

    Returns
    -------
    ndmi : np.ndarray  (H, W), float32
    """
    nir   = nir.astype(np.float32)
    swir1 = swir1.astype(np.float32)
    ndmi  = (nir - swir1) / (nir + swir1 + _EPS)
    return np.clip(ndmi, -1.0, 1.0)


# ?????????????????????????????????????????????
#  Convenience: compute all at once
# ?????????????????????????????????????????????

def compute_all_indices(band_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Compute all four spectral indices from a dictionary of named bands.

    Parameters
    ----------
    band_dict : dict with keys 'green', 'red', 'nir', 'swir1'
                Each value is a (H, W) np.ndarray.

    Returns
    -------
    dict with keys 'ndvi', 'ndbi', 'ndwi', 'ndmi'
    """
    required = {"green", "red", "nir", "swir1"}
    missing = required - set(band_dict.keys())
    if missing:
        raise KeyError(f"Missing bands for index computation: {missing}")

    import config
    
    processed_bands = {}
    is_l2 = getattr(config, "IS_LEVEL2_DATA", False)
    
    for band_name, band_data in band_dict.items():
        data = band_data.astype(np.float32)
        if is_l2:
            # Level-2 Surface Reflectance Conversion
            data = 0.0000275 * data - 0.2
            data = np.clip(data, 0.0, 1.0)
        processed_bands[band_name] = data

    return {
        "ndvi": compute_ndvi(processed_bands["nir"],   processed_bands["red"]),
        "ndbi": compute_ndbi(processed_bands["swir1"], processed_bands["nir"]),
        "ndwi": compute_ndwi(processed_bands["green"], processed_bands["nir"]),
        "ndmi": compute_ndmi(processed_bands["nir"],   processed_bands["swir1"]),
    }
