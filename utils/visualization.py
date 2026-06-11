"""
utils/visualization.py
=======================
All plotting and export utilities for the UHS prediction pipeline.

Functions
---------
plot_index(array, title, cmap, out_path)         – Spectral index heatmap
plot_lst(lst, out_path)                          – Thermal (LST) heatmap
plot_uhs(mask, background, out_path)             – UHS overlay on background
plot_side_by_side(current, predicted, out_path)  – Current vs. predicted UHS
plot_training_curves(history, out_path)          – Loss + metric curves
plot_confusion_matrix(cm, labels, out_path)      – Styled confusion matrix
plot_all_indices(indices_dict, out_path)         – 2x2 grid of all indices
plot_uhs_change(change_dict, out_path)           – UHS expansion map
save_figure(fig, path, dpi)                      – Safe figure save + close
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (works without display)
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from typing import Dict, List, Optional, Tuple


_DPI = 150


def save_figure(fig: plt.Figure, path: str, dpi: int = _DPI) -> None:
    """Save a figure to disk and close it to free memory."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [vis] Saved -> {path}")


# ?????????????????????????????????????????????
#  Spectral Index Heatmap
# ?????????????????????????????????????????????

def plot_index(
    array:    np.ndarray,
    title:    str = "Index",
    cmap:     str = "RdYlGn",
    vmin:     float = -1.0,
    vmax:     float = 1.0,
    out_path: Optional[str] = None,
) -> plt.Figure:
    """
    Render a spectral index as a false-colour heatmap.

    Parameters
    ----------
    array    : (H, W) float32 index values
    title    : Plot title
    cmap     : Matplotlib colormap name
    vmin/vmax: Colorbar clipping range
    out_path : If given, save figure at this path

    Returns
    -------
    fig : plt.Figure
    """
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    im = ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    cbar.outline.set_edgecolor("white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=12)
    ax.axis("off")

    if out_path:
        save_figure(fig, out_path)
    return fig


# ?????????????????????????????????????????????
#  LST Thermal Heatmap
# ?????????????????????????????????????????????

def plot_lst(
    lst:      np.ndarray,
    out_path: Optional[str] = None,
) -> plt.Figure:
    """
    Render Land Surface Temperature as an inferno heatmap with a Celsius colorbar.
    """
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#0d0d0d")
    ax.set_facecolor("#0d0d0d")

    im = ax.imshow(lst, cmap="inferno", interpolation="bilinear")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Temperature (°C)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    cbar.outline.set_edgecolor("white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Annotate mean and threshold
    lst_mean = np.nanmean(lst)
    lst_std  = np.nanstd(lst)
    thresh   = lst_mean + 2 * lst_std
    ax.set_title(
        f"Land Surface Temperature\n"
        f"mu = {lst_mean:.1f}°C | sigma = {lst_std:.1f}°C | UHS threshold = {thresh:.1f}°C",
        color="white", fontsize=11, fontweight="bold", pad=10,
    )
    ax.axis("off")

    if out_path:
        save_figure(fig, out_path)
    return fig


# ?????????????????????????????????????????????
#  UHS Overlay Map
# ?????????????????????????????????????????????

def plot_uhs(
    mask:       np.ndarray,
    background: Optional[np.ndarray] = None,
    out_path:   Optional[str] = None,
    title:      str = "Urban Hot Spots (UHS)",
) -> plt.Figure:
    """
    Overlay UHS binary mask (red) on a greyscale background (LST or NDVI).
    """
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#111111")
    ax.set_facecolor("#111111")

    if background is not None:
        bg_norm = (background - np.nanmin(background)) / (
            np.nanmax(background) - np.nanmin(background) + 1e-8
        )
        ax.imshow(bg_norm, cmap="gray", alpha=0.75)
    else:
        ax.imshow(np.zeros_like(mask), cmap="gray", alpha=0.0)

    # Hotspot overlay
    hs_rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    hs_rgba[mask == 1, 0] = 1.0   # Red
    hs_rgba[mask == 1, 3] = 0.85  # Alpha
    ax.imshow(hs_rgba, interpolation="nearest")

    legend_elements = [
        Patch(facecolor="#ff3300", alpha=0.85, label="Urban Hot Spot"),
        Patch(facecolor="gray",    alpha=0.5,  label="Background"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              framealpha=0.4, labelcolor="white", facecolor="#222222")

    coverage = 100.0 * mask.sum() / mask.size
    ax.set_title(
        f"{title}\nCoverage: {coverage:.1f}% of scene",
        color="white", fontsize=13, fontweight="bold", pad=10,
    )
    ax.axis("off")

    if out_path:
        save_figure(fig, out_path)
    return fig


# ?????????????????????????????????????????????
#  Side-by-Side: Current vs. Predicted UHS
# ?????????????????????????????????????????????

def plot_side_by_side(
    current:   np.ndarray,
    predicted: np.ndarray,
    background: Optional[np.ndarray] = None,
    out_path:  Optional[str] = None,
) -> plt.Figure:
    """
    Two-panel comparison: current UHS vs. predicted future UHS.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#111111")

    def _render_panel(ax, mask, bg, title):
        ax.set_facecolor("#111111")
        if bg is not None:
            bg_n = (bg - np.nanmin(bg)) / (np.nanmax(bg) - np.nanmin(bg) + 1e-8)
            ax.imshow(bg_n, cmap="gray", alpha=0.7)
        rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
        rgba[mask == 1, 0] = 1.0
        rgba[mask == 1, 3] = 0.85
        ax.imshow(rgba)
        cov = 100.0 * mask.sum() / mask.size
        ax.set_title(f"{title}\nCoverage: {cov:.1f}%", color="white",
                     fontsize=12, fontweight="bold")
        ax.axis("off")

    _render_panel(axes[0], current,   background, "Current UHS")
    _render_panel(axes[1], predicted, background, "Predicted Future UHS")

    plt.tight_layout()

    if out_path:
        save_figure(fig, out_path)
    return fig


# ?????????????????????????????????????????????
#  Training Curves
# ?????????????????????????????????????????????

def plot_training_curves(
    history:  Dict[str, List[float]],
    out_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot loss, Dice, and IoU curves for train and validation.

    Parameters
    ----------
    history : dict with keys like 'train_loss', 'val_loss',
              'train_dice', 'val_dice', 'train_iou', 'val_iou'
    """
    keys = list(history.keys())
    metrics = list({k.replace("train_", "").replace("val_", "") for k in keys})
    n = len(metrics)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), facecolor="#1a1a2e")
    if n == 1:
        axes = [axes]

    palette = {"train": "#00d4ff", "val": "#ff6b6b"}

    for ax, metric in zip(axes, metrics):
        ax.set_facecolor("#12122a")
        for split, color in palette.items():
            key = f"{split}_{metric}"
            if key in history:
                epochs = range(1, len(history[key]) + 1)
                ax.plot(epochs, history[key], color=color, linewidth=2.0,
                        label=split.capitalize(), alpha=0.9)
        ax.set_title(metric.upper(), color="white", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", color="white")
        ax.tick_params(colors="white")
        ax.spines[["top", "right"]].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#555577")
        ax.legend(framealpha=0.3, labelcolor="white", facecolor="#222244")
        ax.yaxis.label.set_color("white")

    fig.suptitle("Training History", color="white", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()

    if out_path:
        save_figure(fig, out_path)
    return fig


# ?????????????????????????????????????????????
#  Confusion Matrix
# ?????????????????????????????????????????????

def plot_confusion_matrix(
    cm:       np.ndarray,
    labels:   List[str] = ["Non-UHS", "UHS"],
    out_path: Optional[str] = None,
) -> plt.Figure:
    """
    Styled confusion matrix heatmap.

    Parameters
    ----------
    cm     : (2, 2) int array  [[TN, FP], [FN, TP]]
    labels : class labels
    """
    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    cax = ax.imshow(cm, cmap="Blues")
    fig.colorbar(cax, ax=ax)

    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{val:,}", ha="center", va="center",
                    fontsize=13, fontweight="bold", color=color)

    ax.set_xticks(range(n));  ax.set_xticklabels(labels, color="white")
    ax.set_yticks(range(n));  ax.set_yticklabels(labels, color="white", rotation=90, va="center")
    ax.set_xlabel("Predicted", color="white", fontsize=11)
    ax.set_ylabel("Actual",    color="white", fontsize=11)
    ax.set_title("Confusion Matrix", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")

    if out_path:
        save_figure(fig, out_path)
    return fig


# ?????????????????????????????????????????????
#  2x2 Grid of All Indices
# ?????????????????????????????????????????????

def plot_all_indices(
    indices_dict: Dict[str, np.ndarray],
    out_path:     Optional[str] = None,
) -> plt.Figure:
    """
    2x2 panel showing NDVI, NDBI, NDWI, NDMI side-by-side.
    """
    configs = {
        "ndvi": ("NDVI",  "RdYlGn"),
        "ndbi": ("NDBI",  "RdYlBu_r"),
        "ndwi": ("NDWI",  "Blues"),
        "ndmi": ("NDMI",  "BrBG"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor="#1a1a2e")
    axes = axes.flatten()

    for ax, (key, (title, cmap)) in zip(axes, configs.items()):
        ax.set_facecolor("#1a1a2e")
        if key in indices_dict:
            im = ax.imshow(indices_dict[key], cmap=cmap, vmin=-1, vmax=1,
                           interpolation="bilinear")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
            cbar.outline.set_edgecolor("white")
        ax.set_title(title, color="white", fontsize=12, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Remote Sensing Indices", color="white", fontsize=16,
                 fontweight="bold", y=1.01)
    plt.tight_layout()

    if out_path:
        save_figure(fig, out_path)
    return fig


# ?????????????????????????????????????????????
#  UHS Change Map
# ?????????????????????????????????????????????

def plot_uhs_change(
    change_dict: Dict[str, np.ndarray],
    out_path:    Optional[str] = None,
) -> plt.Figure:
    """
    Visualize UHS spatial change (new, lost, persistent hotspots).
    """
    fig, ax = plt.subplots(figsize=(8, 7), facecolor="#111111")
    ax.set_facecolor("#111111")

    # Build RGB overlay
    h, w = change_dict["persistent_hs"].shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[change_dict["persistent_hs"] == 1] = [1.0, 0.4, 0.0]   # orange – persistent
    rgb[change_dict["new_hotspots"]   == 1] = [1.0, 0.0, 0.0]   # red    – new
    rgb[change_dict["lost_hotspots"]  == 1] = [0.0, 0.7, 1.0]   # cyan   – lost

    ax.imshow(rgb, interpolation="nearest")

    legend_elements = [
        Patch(facecolor="#ff6600", label="Persistent UHS"),
        Patch(facecolor="#ff0000", label="New UHS (expansion)"),
        Patch(facecolor="#00b3ff", label="Lost UHS (cooling)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              framealpha=0.5, labelcolor="white", facecolor="#222222")

    exp = change_dict.get("expansion_pct", 0.0)
    ax.set_title(
        f"UHS Spatial Change  |  Area change: {exp:+.1f}%",
        color="white", fontsize=13, fontweight="bold", pad=10,
    )
    ax.axis("off")

    if out_path:
        save_figure(fig, out_path)
    return fig
