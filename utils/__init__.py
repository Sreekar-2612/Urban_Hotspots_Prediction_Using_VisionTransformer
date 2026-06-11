"""
utils/
======
Utility package for the Urban Hot Spot (UHS) prediction pipeline.

Modules
-------
data_io       – GeoTIFF I/O, raster alignment, normalization
indices       – Remote sensing indices (NDVI, NDBI, NDWI, NDMI)
lst           – Land Surface Temperature computation pipeline
hotspot       – Urban Hot Spot mask generation
visualization – All plotting and export utilities
metrics       – Segmentation metrics (Dice, IoU, accuracy)
"""

from .data_io       import load_geotiff, save_geotiff, align_rasters, normalize_band
from .indices       import compute_ndvi, compute_ndbi, compute_ndwi, compute_ndmi
from .lst           import compute_lst
from .hotspot       import generate_uhs_mask, compute_hotspot_stats
from .visualization import (
    plot_index, plot_lst, plot_uhs, plot_side_by_side,
    plot_training_curves, plot_confusion_matrix,
    save_figure,
)
from .metrics       import dice_score, iou_score, pixel_accuracy, compute_confusion_matrix

__all__ = [
    "load_geotiff", "save_geotiff", "align_rasters", "normalize_band",
    "compute_ndvi", "compute_ndbi", "compute_ndwi", "compute_ndmi",
    "compute_lst",
    "generate_uhs_mask", "compute_hotspot_stats",
    "plot_index", "plot_lst", "plot_uhs", "plot_side_by_side",
    "plot_training_curves", "plot_confusion_matrix", "save_figure",
    "dice_score", "iou_score", "pixel_accuracy", "compute_confusion_matrix",
]
