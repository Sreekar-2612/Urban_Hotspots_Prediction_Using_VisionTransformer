# Urban Hot Spot Prediction Using CNN & Remote Sensing

> **Research Implementation** — Reproducing the pipeline from:
> *"Prediction of Potential Urban Hot Spots in Urban Environments Using Convolutional Neural Networks and Remote Sensing Techniques"*

---

## Overview

This repository implements a complete deep-learning pipeline that:

1. Ingests **Landsat 8** satellite imagery, DEM, LULC, and population data
2. Computes spectral indices — **NDVI, NDBI, NDWI, NDMI**
3. Derives **Land Surface Temperature (LST)** from the thermal band
4. Generates **Urban Hot Spot (UHS) masks** using statistical thresholding
5. Trains a **U-Net-style CNN** (`UHSNet`) for pixel-wise UHS segmentation
6. Predicts **current and future UHS** distributions from projected inputs
7. Exports **publication-quality visualizations**

---

## Project Structure

```
PAPER_URBAN_HOTSPOTS/
│
├── data/
│   ├── raw/               ← Real GeoTIFFs (Landsat bands, DEM, LULC, Pop.)
│   ├── processed/         ← Aligned / pre-processed arrays
│   └── synthetic/         ← Auto-generated demo data
│
├── notebooks/
│   └── exploration.ipynb  ← Step-by-step EDA notebook
│
├── models/
│   └── checkpoints/       ← Saved model weights (best_uhsnet.pt)
│
├── outputs/
│   ├── indices/           ← NDVI, NDBI, NDWI, NDMI PNGs
│   ├── lst/               ← LST heatmaps
│   ├── hotspots/          ← UHS mask PNGs
│   ├── predictions/       ← Model prediction outputs
│   └── plots/             ← Training curves, confusion matrices
│
├── utils/
│   ├── __init__.py
│   ├── data_io.py         ← GeoTIFF I/O, alignment, normalization
│   ├── indices.py         ← NDVI / NDBI / NDWI / NDMI
│   ├── lst.py             ← Full 5-step LST pipeline
│   ├── hotspot.py         ← UHS mask generation (LST > μ + 2σ)
│   ├── visualization.py   ← All plotting utilities (dark-mode)
│   └── metrics.py         ← Dice, IoU, accuracy, confusion matrix
│
├── config.py              ← All hyperparameters & paths
├── dataset.py             ← PyTorch Dataset + patch extraction
├── model.py               ← UHSNet encoder-decoder CNN
├── train.py               ← Training pipeline
├── predict.py             ← Inference (current & future UHS)
├── generate_synthetic.py  ← Synthetic demo data generator
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install Dependencies

```bash
# Clone the repo
cd PAPER_URBAN_HOTSPOTS

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# Install requirements
pip install -r requirements.txt
```

> **GDAL / rasterio on Windows**: If `pip install rasterio` fails, use:
> ```bash
> conda install -c conda-forge rasterio
> ```

---

### 2. Generate Synthetic Demo Data

```bash
python generate_synthetic.py
# Options:
#   --size 256   (smaller scene for quick testing)
#   --seed 42
```

This creates realistic Landsat-band arrays, DEM, population, and LULC in `data/synthetic/`.

---

### 3. Train UHSNet

```bash
# Train on synthetic data (default):
python train.py

# Train on real GeoTIFFs in data/raw/:
python train.py --data real

# Custom hyperparameters:
python train.py --epochs 30 --batch 8 --lr 5e-4
```

Training outputs:
- `models/checkpoints/best_uhsnet.pt` — best model checkpoint
- `outputs/indices/` — NDVI, NDBI, NDWI, NDMI maps
- `outputs/lst/` — LST heatmap
- `outputs/hotspots/` — ground-truth UHS mask
- `outputs/plots/` — training curves + history JSON

---

### 4. Predict Urban Hot Spots

```bash
# Predict both current and future UHS + generate change map:
python predict.py --mode both

# Current only:
python predict.py --mode current

# Future only:
python predict.py --mode future
```

Prediction outputs:
- `outputs/predictions/current_uhs_binary.png`
- `outputs/predictions/future_uhs_binary.png`
- `outputs/predictions/uhs_current_vs_future.png`
- `outputs/predictions/uhs_change_map.png`
- `outputs/predictions/metrics.json`

---

### 5. Explore in Jupyter

```bash
jupyter notebook notebooks/exploration.ipynb
```

---

## Using Real Landsat 8 Data

### Required Files (place in `data/raw/`)

| Filename            | Description                         | Landsat 8 Band |
|---------------------|-------------------------------------|----------------|
| `band_green.tif`    | Green reflectance                   | Band 2         |
| `band_red.tif`      | Red reflectance                     | Band 3         |
| `band_nir.tif`      | Near-Infrared reflectance           | Band 4         |
| `band_swir1.tif`    | SWIR1 reflectance                   | Band 5         |
| `band_tir.tif`      | Thermal Infrared DN (Band 10)       | Band 10        |
| `dem.tif`           | Digital Elevation Model [m]         | —              |
| `population.tif`    | Population density [persons/km²]    | —              |
| `lulc.tif`          | LULC classification map             | —              |
| `lulc_future.tif`   | Projected LULC *(optional)*         | —              |
| `population_future.tif` | Projected population *(optional)* | —           |

### Download Links
- **Landsat 8**: [USGS EarthExplorer](https://earthexplorer.usgs.gov/)
- **DEM (SRTM)**: [NASA EarthData](https://earthdata.nasa.gov/) or USGS 3DEP
- **LULC**: [ESA WorldCover](https://worldcover2021.esa.int/) or [NLCD](https://www.mrlc.gov/)
- **Population**: [WorldPop](https://www.worldpop.org/) or [LandScan](https://landscan.ornl.gov/)

> All rasters must be **co-registered** (same CRS, extent, and resolution).
> Use `utils.data_io.align_rasters()` or QGIS/GDAL to pre-process.

---

## Key Algorithms

### Spectral Indices

| Index | Formula | Sensitivity |
|-------|---------|-------------|
| NDVI | `(NIR − RED) / (NIR + RED)` | Vegetation density |
| NDBI | `(SWIR1 − NIR) / (SWIR1 + NIR)` | Urban built-up |
| NDWI | `(GREEN − NIR) / (GREEN + NIR)` | Water bodies |
| NDMI | `(NIR − SWIR1) / (NIR + SWIR1)` | Moisture / wetness |

### LST Computation (5 Steps)

```
Step 1  L_λ   = ML × Qcal + AL                          (TOA Radiance)
Step 2  BT    = K2 / ln(K1 / L_λ + 1) − 273.15         (Brightness Temperature, °C)
Step 3  Pv    = [(NDVI − NDVImin) / (NDVImax − NDVImin)]²   (Vegetation Proportion)
Step 4  ε     = 0.004 × Pv + 0.986                      (Emissivity)
Step 5  LST   = BT / [1 + (λ × BT / ρ) × ln(ε)]        (Land Surface Temperature, °C)
```

### UHS Threshold

```
UHS(x, y) = 1   if   LST(x, y) > mean(LST) + 2 × std(LST)
           = 0   otherwise
```

---

## Model Architecture (UHSNet)

```
Input (B, 7, H, W)
│
├── Encoder Block 1: Conv→BN→ReLU×2   32  ch  → MaxPool
├── Encoder Block 2: Conv→BN→ReLU×2   64  ch  → MaxPool → Dropout
├── Encoder Block 3: Conv→BN→ReLU×2   128 ch  → MaxPool → Dropout
│
├── Bottleneck:       Conv→BN→ReLU×2   256 ch
│
├── Decoder Block 3: ConvTranspose + skip3 → Conv×2   128 ch
├── Decoder Block 2: ConvTranspose + skip2 → Conv×2    64 ch
├── Decoder Block 1: ConvTranspose + skip1 → Conv×2    32 ch
│
└── Output: Conv 1×1 → (B, 1, H, W)  [logits]
           sigmoid → probability map
```

---

## Configuration

All hyperparameters are in `config.py`:

```python
PATCH_SIZE      = 64      # Training patch size
BATCH_SIZE      = 16      # Mini-batch size
NUM_EPOCHS      = 50      # Max training epochs
LEARNING_RATE   = 1e-3    # Adam LR
EARLY_STOP_PAT  = 10      # Early stopping patience
MODEL_BASE_FILTERS = 32   # First encoder stage filter count
UHS_THRESHOLD_SIGMA = 2.0 # σ multiplier for UHS thresholding
```

---

## Metrics

| Metric | Description |
|--------|-------------|
| **Dice / F1** | `2|P∩T| / (|P|+|T|)` — primary UHS segmentation metric |
| **IoU** | `|P∩T| / |P∪T|` — Jaccard index |
| **Pixel Accuracy** | `(TP+TN) / N` |

---

## GPU Support

The pipeline automatically uses CUDA if available:

```python
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

To force CPU:
```bash
CUDA_VISIBLE_DEVICES="" python train.py
```

---

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{urban_hotspot_cnn,
  title   = {Prediction of Potential Urban Hot Spots in Urban Environments
             Using Convolutional Neural Networks and Remote Sensing Techniques},
  journal = {[Journal Name]},
  year    = {[Year]},
}
```

---

## License

MIT License. See `LICENSE` for details.
