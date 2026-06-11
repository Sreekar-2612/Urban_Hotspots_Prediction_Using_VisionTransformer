"""
utils/hotspot.py
================
Urban Hot Spot (UHS) mask generation from Land Surface Temperature (LST).

The paper defines a UHS pixel as any location where:

    LST > mean(LST) + sigma x std(LST)

where sigma = 2.0 by default (2-sigma threshold).

Functions
---------
generate_uhs_mask(lst, sigma)         – Binary UHS mask
compute_hotspot_stats(mask, lst)      – Coverage, centroid, mean temp
majority_filter(mask, kernel_size)    – Remove small noisy patches
"""

import numpy as np
from typing import Dict, Optional, Tuple


# ?????????????????????????????????????????????
#  UHS Binary Mask
# ?????????????????????????????????????????????

def generate_uhs_mask(
    lst:   np.ndarray,
    sigma: float = 2.0,
) -> np.ndarray:
    """
    Generate a binary Urban Hot Spot mask from LST.

    A pixel is classified as a UHS if:
        LST(x, y) > mean(LST) + sigma x std(LST)

    Parameters
    ----------
    lst   : np.ndarray  (H, W), float32  Land Surface Temperature [°C]
    sigma : float        Threshold multiplier (default = 2.0 as per paper)

    Returns
    -------
    mask : np.ndarray  (H, W), uint8
           1 = Urban Hot Spot, 0 = Non-hotspot
    """
    lst = lst.astype(np.float32)

    # Ignore NaN pixels in statistics
    lst_mean = float(np.nanmean(lst))
    lst_std  = float(np.nanstd(lst))

    threshold = lst_mean + sigma * lst_std
    mask = (lst > threshold).astype(np.uint8)

    # NaN pixels -> 0 (not a hotspot)
    mask[np.isnan(lst)] = 0

    return mask


# ?????????????????????????????????????????????
#  Hotspot Statistics
# ?????????????????????????????????????????????

def compute_hotspot_stats(
    mask: np.ndarray,
    lst:  Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute summary statistics for a UHS binary mask.

    Parameters
    ----------
    mask : np.ndarray  (H, W)  Binary UHS mask (0/1)
    lst  : np.ndarray  (H, W)  Optional LST array for temperature stats

    Returns
    -------
    stats : dict with keys:
        'total_pixels'      – total pixels in the scene
        'hotspot_pixels'    – number of hotspot pixels
        'coverage_pct'      – percentage of scene that is UHS
        'centroid_row'      – row coordinate of centroid
        'centroid_col'      – col coordinate of centroid
        'mean_lst_hotspot'  – mean LST within hotspot (if lst provided)
        'max_lst_hotspot'   – max LST within hotspot (if lst provided)
    """
    total   = mask.size
    hs_pix  = int(mask.sum())
    coverage = 100.0 * hs_pix / total if total > 0 else 0.0

    # Centroid of hotspot region
    if hs_pix > 0:
        rows, cols = np.where(mask == 1)
        centroid_row = float(rows.mean())
        centroid_col = float(cols.mean())
    else:
        centroid_row = centroid_col = float("nan")

    stats: Dict[str, float] = {
        "total_pixels":   float(total),
        "hotspot_pixels": float(hs_pix),
        "coverage_pct":   coverage,
        "centroid_row":   centroid_row,
        "centroid_col":   centroid_col,
    }

    if lst is not None and hs_pix > 0:
        lst_vals = lst[mask == 1].astype(np.float32)
        stats["mean_lst_hotspot"] = float(np.nanmean(lst_vals))
        stats["max_lst_hotspot"]  = float(np.nanmax(lst_vals))

    return stats


# ?????????????????????????????????????????????
#  Post-processing: Majority Filter
# ?????????????????????????????????????????????

def majority_filter(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Apply a morphological majority filter to remove isolated noisy pixels.

    Uses OpenCV morphological opening (erosion followed by dilation)
    to remove small-area false positives, then closing to fill gaps.

    Parameters
    ----------
    mask        : np.ndarray  (H, W)  Binary UHS mask
    kernel_size : int          Structuring element size (default = 3)

    Returns
    -------
    filtered_mask : np.ndarray  (H, W), uint8
    """
    try:
        import cv2
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        # Opening: removes small hot pixel noise
        opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        # Closing: fills small gaps within UHS clusters
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        return closed
    except ImportError:
        # Fallback: simple convolution-based majority vote
        from scipy.ndimage import uniform_filter
        smooth = uniform_filter(mask.astype(float), size=kernel_size)
        return (smooth >= 0.5).astype(np.uint8)


# ?????????????????????????????????????????????
#  UHS Change Detection
# ?????????????????????????????????????????????

def compute_uhs_change(
    mask_current:  np.ndarray,
    mask_predicted: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compare current and predicted UHS masks to quantify urban heat expansion.

    Returns
    -------
    dict with:
        'new_hotspots'      – pixels that become UHS in predicted (not in current)
        'lost_hotspots'     – pixels that were UHS but no longer in predicted
        'persistent_hs'     – UHS in both current and predicted
        'expansion_pct'     – percentage increase in UHS area
    """
    new_hs  = ((mask_predicted == 1) & (mask_current == 0)).astype(np.uint8)
    lost_hs = ((mask_predicted == 0) & (mask_current == 1)).astype(np.uint8)
    persist = ((mask_predicted == 1) & (mask_current == 1)).astype(np.uint8)

    current_area   = float(mask_current.sum())
    predicted_area = float(mask_predicted.sum())
    expansion_pct  = (
        100.0 * (predicted_area - current_area) / current_area
        if current_area > 0 else 0.0
    )

    return {
        "new_hotspots":   new_hs,
        "lost_hotspots":  lost_hs,
        "persistent_hs":  persist,
        "expansion_pct":  expansion_pct,
    }
