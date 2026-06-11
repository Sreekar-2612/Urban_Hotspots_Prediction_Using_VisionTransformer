"""
generate_synthetic.py
=====================
Generate realistic synthetic remote sensing data for the UHS pipeline demo.

This script creates GeoTIFF-like arrays that mimic a Landsat 8 scene over
a synthetic urban area.  The generated data can be used to run the entire
pipeline end-to-end without requiring real satellite downloads.

Outputs (saved to data/synthetic/)
-----------------------------------
  bands/
    band_green.npy    – Green band reflectance
    band_red.npy      – Red band reflectance
    band_nir.npy      – NIR band reflectance
    band_swir1.npy    – SWIR1 band reflectance
    band_tir.npy      – Thermal Infrared DN (for LST computation)
  auxiliary/
    dem.npy           – Digital Elevation Model [m]
    population.npy    – Population density [persons/km2]
    lulc.npy          – Land Use / Land Cover class labels
  future/
    lulc_future.npy       – Projected LULC (urban growth)
    population_future.npy – Projected population

Usage
-----
    python generate_synthetic.py
    python generate_synthetic.py --size 256 --seed 7
"""

import os
import sys
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter

# ?? make sure project root is on sys.path ??????????????????????????
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def _set_seed(seed: int) -> None:
    np.random.seed(seed)


def _smooth(arr: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """Apply Gaussian blur for spatial continuity."""
    return gaussian_filter(arr, sigma=sigma)


# ?????????????????????????????????????????????????????????????????
#  Urban landscape mask generation
# ?????????????????????????????????????????????????????????????????

def _make_urban_mask(H: int, W: int) -> np.ndarray:
    """
    Create a synthetic urban footprint mask (1 = urban, 0 = non-urban).

    The layout has:
        - Dense urban core (centre)
        - Suburban zones around the core
        - Outlying districts (smaller blobs)
    """
    mask = np.zeros((H, W), dtype=np.float32)

    def _circle(cx, cy, r, intensity=1.0):
        y, x = np.ogrid[:H, :W]
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        mask[dist < r] = intensity

    # Main urban core
    _circle(W // 2, H // 2, min(H, W) // 5, 1.0)
    # Suburban rings
    for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        cx = int(W // 2 + np.cos(angle) * W // 4)
        cy = int(H // 2 + np.sin(angle) * H // 4)
        _circle(cx, cy, min(H, W) // 10, 0.7)

    return np.clip(_smooth(mask, sigma=8), 0, 1)


# ?????????????????????????????????????????????????????????????????
#  Band Simulation
# ?????????????????????????????????????????????????????????????????

def generate_optical_bands(H: int, W: int, urban: np.ndarray) -> dict:
    """
    Simulate Landsat 8 OLI surface reflectance bands.

    Urban pixels have:
        high SWIR1 (built surfaces absorb / reflect IR)
        low NIR    (less vegetation)
    Vegetated pixels have:
        high NIR
        low SWIR1
    """
    # Base reflectance noise
    noise = np.random.rand(H, W).astype(np.float32) * 0.05

    # NIR: high in vegetation zones, low in urban
    nir  = _smooth(0.4 * (1 - urban) + 0.08 * urban + noise, sigma=4)
    nir  = np.clip(nir, 0.02, 0.6)

    # Red: moderate everywhere, slightly higher in urban
    red  = _smooth(0.08 + 0.06 * urban + noise, sigma=3)
    red  = np.clip(red, 0.02, 0.3)

    # Green: higher in vegetated, moderate urban
    green = _smooth(0.07 + 0.03 * (1 - urban) + noise, sigma=3)
    green = np.clip(green, 0.02, 0.25)

    # SWIR1: high in urban / dry surfaces, low in vegetation
    swir1 = _smooth(0.1 + 0.25 * urban + noise, sigma=4)
    swir1 = np.clip(swir1, 0.02, 0.5)

    return {"green": green, "red": red, "nir": nir, "swir1": swir1}


def generate_thermal_band(H: int, W: int, urban: np.ndarray) -> np.ndarray:
    """
    Simulate Landsat 8 Band 10 thermal DN values.

    Urban surfaces are hotter -> higher DN.
    The thermal contrast creates the Urban Heat Island (UHI) effect
    that the UHS thresholding method detects.

    Realistic DN range for Band 10: ~19,000–25,000
    """
    # Base thermal field (ambient temperature gradient)
    base = np.random.rand(H, W).astype(np.float32) * 500
    # Urban heat island: urban core -> +2000–3000 DN above background
    uhi  = urban * 3000.0
    # Add hot spots (random elevated patches inside urban area)
    hotspot_noise = np.random.rand(H, W).astype(np.float32)
    hotspot_noise = _smooth(hotspot_noise, sigma=6) * urban * 1500.0
    # Composite
    tir = 20000 + base + _smooth(uhi, sigma=10) + hotspot_noise
    return np.clip(tir, 15000, 28000).astype(np.float32)


# ?????????????????????????????????????????????????????????????????
#  Auxiliary Layers
# ?????????????????????????????????????????????????????????????????

def generate_dem(H: int, W: int) -> np.ndarray:
    """
    Generate a synthetic DEM [metres].

    Models gentle hills rising toward the scene edges,
    with urban areas located in the valley floor.
    """
    y, x = np.mgrid[:H, :W]
    # Radial gradient (higher at edges)
    cx, cy = W / 2, H / 2
    dist = np.sqrt(((x - cx) / (W / 2)) ** 2 + ((y - cy) / (H / 2)) ** 2)
    dem  = 100 + dist * 300 + np.random.rand(H, W) * 20
    dem  = _smooth(dem, sigma=20)
    return dem.astype(np.float32)


def generate_population(H: int, W: int, urban: np.ndarray) -> np.ndarray:
    """
    Generate synthetic population density [persons / km2].

    Urban core: 5000–15000 persons/km2
    Suburban:   1000–5000
    Rural:      < 500
    """
    pop = 500 + urban * 14500 + np.random.rand(H, W).astype(np.float32) * 500
    pop = _smooth(pop, sigma=6)
    return np.clip(pop, 0, 20000).astype(np.float32)


def generate_lulc(H: int, W: int, urban: np.ndarray) -> np.ndarray:
    """
    Generate a synthetic LULC classification map.

    Classes:
        0 – Water
        1 – Bare soil / desert
        2 – Grassland / scrub
        3 – Cropland
        4 – Forest
        5 – Urban low density
        6 – Urban high density
    """
    lulc = np.zeros((H, W), dtype=np.uint8)

    # Base: assign non-urban classes from random field
    base_class = (np.random.rand(H, W) * 5).astype(np.uint8)  # 0–4
    lulc = base_class

    # Water: small circular body near top-left
    y, x = np.ogrid[:H, :W]
    water_mask = ((x - W // 6) ** 2 + (y - H // 6) ** 2) < (min(H, W) // 12) ** 2
    lulc[water_mask] = 0

    # Urban overlay
    lulc[(urban > 0.3) & (urban <= 0.7)] = 5   # low-density urban
    lulc[urban > 0.7] = 6                       # high-density urban core

    return lulc.astype(np.uint8)


# ?????????????????????????????????????????????????????????????????
#  Future Projections (simple urban sprawl model)
# ?????????????????????????????????????????????????????????????????

def generate_future_lulc(lulc: np.ndarray, urban: np.ndarray, growth_rate: float = 0.60) -> np.ndarray:
    """
    Project LULC forward in time by converting suburban/rural pixels
    adjacent to the urban fringe to low-density urban.

    growth_rate : fraction of fringe non-urban pixels converted to urban.
                  Set to 0.60 so ~10-15% of scene changes, producing a
                  clearly different future LST and UHS prediction.
    """
    future = lulc.copy()
    # Wider fringe: include all pixels with moderate urban influence
    fringe = (urban > 0.08) & (urban <= 0.50) & (lulc < 5)
    n_convert = int(fringe.sum() * growth_rate)
    convert_idx = np.argwhere(fringe)
    if n_convert > 0 and len(convert_idx) > 0:
        chosen = convert_idx[
            np.random.choice(len(convert_idx), min(n_convert, len(convert_idx)), replace=False)
        ]
        # Pixels closer to urban core become low-density (5), outermost become bare (1)
        future[chosen[:, 0], chosen[:, 1]] = 5   # -> low-density urban
    # Also densify existing low-density urban to high-density urban core
    densify = (urban > 0.65) & (lulc == 5)
    future[densify] = 6
    return future


def generate_future_population(population: np.ndarray, growth_rate: float = 0.12) -> np.ndarray:
    """
    Project population forward with uniform growth + urban concentration effect.
    """
    return np.clip(population * (1 + growth_rate), 0, 25000).astype(np.float32)


# ?????????????????????????????????????????????????????????????????
#  Save Utilities
# ?????????????????????????????????????????????????????????????????

def _save(arr: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)
    print(f"  [gen] {os.path.relpath(path)!s:50s} {arr.shape}  {arr.dtype}")


# ?????????????????????????????????????????????????????????????????
#  Main
# ?????????????????????????????????????????????????????????????????

def main(H: int, W: int, seed: int) -> None:
    config.make_output_dirs()
    _set_seed(seed)

    base = config.SYNTHETIC_DIR
    bands_dir = os.path.join(base, "bands")
    aux_dir   = os.path.join(base, "auxiliary")
    fut_dir   = os.path.join(base, "future")

    print("\n[gen] Generating synthetic " + str(H) + "x" + str(W) + " remote sensing scene  (seed=" + str(seed) + ")\n")

    # ?? Urban footprint ??????????????????????????????????????????
    urban = _make_urban_mask(H, W)

    # ?? Optical bands ????????????????????????????????????????????
    bands = generate_optical_bands(H, W, urban)
    _save(bands["green"], os.path.join(bands_dir, "band_green.npy"))
    _save(bands["red"],   os.path.join(bands_dir, "band_red.npy"))
    _save(bands["nir"],   os.path.join(bands_dir, "band_nir.npy"))
    _save(bands["swir1"], os.path.join(bands_dir, "band_swir1.npy"))

    # ?? Thermal band ?????????????????????????????????????????????
    tir = generate_thermal_band(H, W, urban)
    _save(tir, os.path.join(bands_dir, "band_tir.npy"))

    # ?? Auxiliary layers ?????????????????????????????????????????
    dem = generate_dem(H, W)
    _save(dem, os.path.join(aux_dir, "dem.npy"))

    pop = generate_population(H, W, urban)
    _save(pop, os.path.join(aux_dir, "population.npy"))

    lulc = generate_lulc(H, W, urban)
    _save(lulc, os.path.join(aux_dir, "lulc.npy"))

    # ?? Future projections ???????????????????????????????????????
    lulc_fut = generate_future_lulc(lulc, urban)
    _save(lulc_fut, os.path.join(fut_dir, "lulc_future.npy"))

    pop_fut = generate_future_population(pop)
    _save(pop_fut, os.path.join(fut_dir, "population_future.npy"))

    print("\n[OK] Synthetic data written to: " + base + "\n")
    print("    Run the pipeline with:\n"
          "      python train.py\n"
          "      python predict.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic UHS demo data")
    parser.add_argument("--size", type=int, default=config.SYNTHETIC_HEIGHT,
                        help="Scene height & width in pixels (default: 512)")
    parser.add_argument("--seed", type=int, default=config.SEED,
                        help="Random seed for reproducibility")
    args = parser.parse_args()
    main(args.size, args.size, args.seed)
