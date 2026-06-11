"""
dataset.py
==========
PyTorch Dataset and DataLoader utilities for the UHS segmentation pipeline.

Architecture
------------
The raw scene is stored as a multi-channel (C, H, W) numpy array:

    Channel 0 – Elevation (DEM)
    Channel 1 – NDVI
    Channel 2 – NDWI
    Channel 3 – NDMI
    Channel 4 – NDBI
    Channel 5 – Population density
    Channel 6 – LULC class (integer, normalized)

Patches of size (C, P, P) are extracted with a sliding window of stride S,
then split 80/20 into train and validation sets.

Classes
-------
HotSpotDataset    – Torch Dataset wrapping patches
build_dataloaders – Helper that builds train/val DataLoaders

Functions
---------
prepare_feature_tensor   – Build (C, H, W) from computed indices & auxiliaries
extract_patches          – Sliding window patch extraction
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Dict, List, Optional, Tuple

import config
from utils.data_io import normalize_band, stack_bands
from utils.indices  import compute_all_indices
from utils.lst      import compute_lst
from utils.hotspot  import generate_uhs_mask


# ?????????????????????????????????????????????
#  Feature Tensor Builder
# ?????????????????????????????????????????????

def prepare_feature_tensor(
    optical_bands: Dict[str, np.ndarray],
    thermal_dn:    np.ndarray,
    dem:           np.ndarray,
    population:    np.ndarray,
    lulc:          np.ndarray,
    lst_constants: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute all remote sensing indices and assemble the feature stack.

    Parameters
    ----------
    optical_bands : dict with keys 'green', 'red', 'nir', 'swir1'
    thermal_dn    : (H, W) thermal band Digital Numbers
    dem           : (H, W) elevation [m]
    population    : (H, W) population density
    lulc          : (H, W) LULC class integers
    lst_constants : optional dict to override default LST constants

    Returns
    -------
    X   : np.ndarray  (C, H, W) normalized feature stack
    lst : np.ndarray  (H, W)    Land Surface Temperature [°C]
    uhs : np.ndarray  (H, W)    Binary UHS mask (uint8)
    """
    if lst_constants is None:
        lst_constants = config.LST_CONSTANTS

    # ?? Spectral indices ??????????????????????????????????????????
    indices = compute_all_indices(optical_bands)

    # ?? LST + UHS mask ????????????????????????????????????????????
    lst_result = compute_lst(
        thermal_dn, indices["ndvi"],
        ML=lst_constants["ML"], AL=lst_constants["AL"],
        K1=lst_constants["K1"], K2=lst_constants["K2"],
        lambda_=lst_constants["lambda_"],
        rho=lst_constants["rho"],
    )
    lst = lst_result["lst"]
    # Exclude water from statistical threshold computation to prevent distortion
    water_mask = (indices["ndwi"] > 0.0) | (lulc == 0) | (lulc == 80)
    lst_land = lst.copy()
    lst_land[water_mask] = np.nan
    uhs = generate_uhs_mask(lst_land, sigma=config.UHS_THRESHOLD_SIGMA)

    # ?? Normalize each feature channel ???????????????????????????
    band_dict = {
        "elevation":  normalize_band(dem),
        "ndvi":       normalize_band(indices["ndvi"],  vmin=-1.0, vmax=1.0),
        "ndwi":       normalize_band(indices["ndwi"],  vmin=-1.0, vmax=1.0),
        "ndmi":       normalize_band(indices["ndmi"],  vmin=-1.0, vmax=1.0),
        "ndbi":       normalize_band(indices["ndbi"],  vmin=-1.0, vmax=1.0),
        "population": normalize_band(population),
        "lulc":       normalize_band(lulc.astype(np.float32)),
    }

    X = stack_bands(band_dict, config.FEATURE_CHANNELS)   # (C, H, W)
    # Fill NaN values with 0.0 to prevent PyTorch CNN from exploding
    X = np.nan_to_num(X, nan=0.0)
    return X, lst, uhs


# ?????????????????????????????????????????????
#  Patch Extraction
# ?????????????????????????????????????????????

def extract_patches(
    X:      np.ndarray,
    y:      np.ndarray,
    patch:  int = config.PATCH_SIZE,
    stride: int = config.PATCH_STRIDE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract overlapping (patch x patch) tiles from scene arrays.

    Parameters
    ----------
    X      : (C, H, W)  feature tensor
    y      : (H, W)     binary UHS mask
    patch  : int         patch spatial size
    stride : int         sliding window stride

    Returns
    -------
    X_patches : (N, C, patch, patch)
    y_patches : (N, patch, patch)
    """
    C, H, W = X.shape
    x_list, y_list = [], []
    
    # Fixed random state for reproducible dropping of empty patches
    rng = np.random.RandomState(42)

    for r in range(0, H - patch + 1, stride):
        for c in range(0, W - patch + 1, stride):
            x_tile = X[:, r:r + patch, c:c + patch]
            # Handle 3D target tensor (PINN mode) vs 2D target mask (baseline mode)
            if y.ndim == 3:
                y_tile = y[:, r:r + patch, c:c + patch]
                hs_pixels = y_tile[0].sum()
            else:
                y_tile = y[r:r + patch, c:c + patch]
                hs_pixels = y_tile.sum()
                
            # Class Imbalance Filtering:
            # Always keep patches that contain hotspots.
            # Only keep 10% of pure background patches to prevent the network from getting lazy.
            if hs_pixels > 0 or rng.rand() < 0.10:
                x_list.append(x_tile)
                y_list.append(y_tile)

    if not x_list:
        raise ValueError(
            f"No patches extracted. Scene ({H},{W}) is smaller than patch size ({patch})."
        )

    return np.stack(x_list, axis=0), np.stack(y_list, axis=0)


# ?????????????????????????????????????????????
#  PyTorch Dataset
# ?????????????????????????????????????????????

class HotSpotDataset(Dataset):
    """
    PyTorch Dataset wrapping pre-extracted UHS patches.

    Parameters
    ----------
    X_patches  : (N, C, P, P) float32  feature patches
    y_patches  : (N, P, P)    uint8    binary UHS label patches
    augment    : bool          apply random flip/rotate augmentation
    """

    def __init__(
        self,
        X_patches: np.ndarray,
        y_patches: np.ndarray,
        augment:   bool = True,
    ) -> None:
        super().__init__()
        assert X_patches.shape[0] == y_patches.shape[0], \
            "X and y must have the same number of patches."
        self.X = X_patches.astype(np.float32)
        self.y = y_patches.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].copy()   # (C, P, P)
        y = self.y[idx].copy()   # (P, P) or (2, P, P)

        if self.augment:
            x, y = self._augment(x, y)

        # In PINN mode, target y already has shape (2, P, P), so we don't unsqueeze it
        if y.ndim == 3:
            return torch.from_numpy(x), torch.from_numpy(y)
        else:
            return torch.from_numpy(x), torch.from_numpy(y).unsqueeze(0)

    @staticmethod
    def _augment(
        x: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Random horizontal flip, vertical flip, and 90° rotation."""
        # Horizontal flip
        if random.random() > 0.5:
            x = np.flip(x, axis=2).copy()   # spatial columns are axis 2
            if y.ndim == 3:
                y = np.flip(y, axis=2).copy()  # y has shape (2, H, W), columns are axis 2
            else:
                y = np.flip(y, axis=1).copy()  # y has shape (H, W), columns are axis 1

        # Vertical flip
        if random.random() > 0.5:
            x = np.flip(x, axis=1).copy()   # spatial rows are axis 1
            if y.ndim == 3:
                y = np.flip(y, axis=1).copy()  # rows are axis 1
            else:
                y = np.flip(y, axis=0).copy()  # rows are axis 0

        # 90-degree rotations
        k = random.randint(0, 3)             # 0/90/180/270°
        if k > 0:
            x = np.rot90(x, k, axes=(1, 2)).copy()
            if y.ndim == 3:
                y = np.rot90(y, k, axes=(1, 2)).copy()
            else:
                y = np.rot90(y, k, axes=(0, 1)).copy()
                
        return x, y


# ?????????????????????????????????????????????
#  DataLoader Builder
# ?????????????????????????????????????????????

def build_dataloaders(
    X_patches:       np.ndarray,
    y_patches:       np.ndarray,
    train_val_split: float = config.TRAIN_VAL_SPLIT,
    batch_size:      int   = config.BATCH_SIZE,
    num_workers:     int   = 0,
    seed:            int   = config.SEED,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation DataLoaders.

    Parameters
    ----------
    X_patches       : (N, C, P, P) patches
    y_patches       : (N, P, P) label patches
    train_val_split : fraction of data for training (default 0.8)
    batch_size      : mini-batch size
    num_workers     : DataLoader workers (0 = main process)
    seed            : random seed for reproducible split

    Returns
    -------
    train_loader, val_loader : DataLoader, DataLoader
    """
    dataset = HotSpotDataset(X_patches, y_patches, augment=True)

    n_total = len(dataset)
    n_train = int(n_total * train_val_split)
    n_val   = n_total - n_train

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=generator)

    # Disable augmentation for val split
    val_ds.dataset = HotSpotDataset(X_patches, y_patches, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"  [dataset] Total patches : {n_total}")
    print(f"  [dataset] Train patches : {n_train}")
    print(f"  [dataset] Val patches   : {n_val}")
    print(f"  [dataset] Batch size    : {batch_size}")

    return train_loader, val_loader


# ?????????????????????????????????????????????
#  Synthetic Data Loader
# ?????????????????????????????????????????????

def load_synthetic_data(base_dir: Optional[str] = None) -> dict:
    """
    Load all synthetic arrays from data/synthetic/.

    Returns
    -------
    dict with keys:
        'optical_bands', 'thermal_dn', 'dem', 'population', 'lulc',
        'lulc_future', 'population_future'
    """
    if base_dir is None:
        base_dir = config.SYNTHETIC_DIR

    bands_dir = os.path.join(base_dir, "bands")
    aux_dir   = os.path.join(base_dir, "auxiliary")
    fut_dir   = os.path.join(base_dir, "future")

    def _load(path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Synthetic file not found: {path}\n"
                                    "Run: python generate_synthetic.py")
        return np.load(path)

    return {
        "optical_bands": {
            "green": _load(os.path.join(bands_dir, "band_green.npy")),
            "red":   _load(os.path.join(bands_dir, "band_red.npy")),
            "nir":   _load(os.path.join(bands_dir, "band_nir.npy")),
            "swir1": _load(os.path.join(bands_dir, "band_swir1.npy")),
        },
        "thermal_dn":         _load(os.path.join(bands_dir, "band_tir.npy")),
        "dem":                _load(os.path.join(aux_dir, "dem.npy")),
        "population":         _load(os.path.join(aux_dir, "population.npy")),
        "lulc":               _load(os.path.join(aux_dir, "lulc.npy")),
        "lulc_future":        _load(os.path.join(fut_dir,  "lulc_future.npy")),
        "population_future":  _load(os.path.join(fut_dir,  "population_future.npy")),
    }
