"""
train.py
========
Training pipeline for UHSNet.

Usage
-----
    # Train on synthetic data (auto-generated if not present):
    python train.py

    # Train on real GeoTIFF data in data/raw/:
    python train.py --data real

    # Override hyperparameters:
    python train.py --epochs 30 --lr 5e-4 --batch 8

Pipeline
--------
1. Load data (synthetic or real GeoTIFF)
2. Compute spectral indices + LST + UHS masks
3. Build multi-channel feature tensor
4. Extract patches -> build DataLoaders
5. Train UHSNet with Adam + CosineAnnealingLR
6. Evaluate Dice / IoU / accuracy on val set each epoch
7. Save best checkpoint + training history plots
"""

import os
import sys
import json
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ?? project imports ?????????????????????????
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from model   import build_model
from dataset import (
    prepare_feature_tensor, extract_patches,
    build_dataloaders, load_synthetic_data,
)
from utils.metrics       import dice_score, iou_score, pixel_accuracy
from utils.visualization import plot_training_curves, plot_all_indices, plot_lst, plot_uhs


# ?????????????????????????????????????????????
#  Reproducibility
# ?????????????????????????????????????????????

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ?????????????????????????????????????????????
#  Loss Function (Dice + BCE combined)
# ?????????????????????????????????????????????

class DiceBCELoss(nn.Module):
    """
    Combined Dice loss + Binary Cross Entropy loss.

    L = ? x BCE + (1 ? ?) x (1 ? Dice)

    Using both losses stabilises training:
    - BCE provides pixel-wise gradient signal
    - Dice loss directly optimises the overlap metric
    """

    def __init__(self, alpha: float = 0.5, smooth: float = 1e-6) -> None:
        super().__init__()
        self.alpha  = alpha
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        # Apply a massive 100x penalty for missing a hotspot to overcome severe pixel-level class imbalance
        pos_weight = torch.tensor([100.0], device=logits.device)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)

        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice  = 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)
        dice_loss = dice.mean()

        return self.alpha * bce_loss + (1 - self.alpha) * dice_loss


class PI_Loss(nn.Module):
    """
    Combined Physics-Informed Neural Network (PINN) Loss for UHS and LST prediction.
    
    L = L_UHS + w_LST * L_LST_MSE + w_pde * L_PDE + w_const * L_consistency
    
    Includes:
    - Data Loss: Dice + BCE on predicted binary UHS hotspots
    - Physics LST Regression Loss: MSE on continuous Land Surface Temperature
    - Thermodynamic PDE Loss: Enforces steady-state 2D thermal diffusion equation
    - Physical Consistency Loss: Enforces that Predicted UHS matches soft statistical thresholding of Predicted LST
    """

    def __init__(self, alpha: float = 0.5, smooth: float = 1e-6) -> None:
        super().__init__()
        self.uhs_criterion = DiceBCELoss(alpha=alpha, smooth=smooth)
        # Fixed Laplacian kernel for 2D spatial thermal diffusion
        # Represents local temperature curvature (d2T/dx2 + d2T/dy2)
        self.register_buffer(
            "laplacian_kernel",
            torch.tensor(
                [[0.,  1., 0.],
                 [1., -4., 1.],
                 [0.,  1., 0.]], dtype=torch.float32
            ).view(1, 1, 3, 3)
        )

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        # outputs shape: (B, 2, H, W) -> Channel 0: T_pred, Channel 1: y_logits (UHS)
        # targets shape: (B, 2, H, W) -> Channel 0: y_uhs,  Channel 1: y_lst
        # inputs shape:  (B, 7, H, W) -> Feature stack
        T_pred = outputs[:, 0:1, :, :]
        y_logits = outputs[:, 1:2, :, :]

        y_uhs = targets[:, 0:1, :, :]
        y_lst = targets[:, 1:2, :, :]

        # 🔩 1. Data-Driven Classification Loss (BCE + Dice)
        loss_uhs = self.uhs_criterion(y_logits, y_uhs)

        # Mask out NaN values in targets (real datasets have NaN border pixels)
        valid_mask = ~torch.isnan(y_lst)
        has_valid = valid_mask.sum() > 0

        # 🔩 2. Continuous LST Data-Driven Regression Loss (MSE)
        if has_valid:
            loss_lst_mse = F.mse_loss(T_pred[valid_mask], y_lst[valid_mask])
        else:
            loss_lst_mse = torch.tensor(0.0, device=T_pred.device)

        # 🔩 3. Physics-Informed Loss (Laplacian PDE Residual)
        # Extract features from input stack:
        # Index 1: ndvi, Index 3: ndmi, Index 4: ndbi, Index 5: population
        ndvi = inputs[:, 1:2, :, :]
        ndmi = inputs[:, 3:4, :, :]
        ndbi = inputs[:, 4:5, :, :]
        pop  = inputs[:, 5:6, :, :]

        # Pad predicted temperature border to keep spatial dims
        T_padded = F.pad(T_pred, (1, 1, 1, 1), mode='replicate')
        
        # Ensure laplacian_kernel is on the correct device
        laplacian_kernel = self.laplacian_kernel.to(T_padded.device)
        laplacian = F.conv2d(T_padded, laplacian_kernel)

        # Evaporative Sinks (cooling coefficients from vegetation and moisture)
        # We use clamping to ensure we don't have negative coefficients
        cooling_coeff = (
            getattr(config, "PDE_C_NDVI", 0.2) * torch.clamp(ndvi, min=0.0) +
            getattr(config, "PDE_C_NDMI", 0.1) * torch.clamp(ndmi, min=0.0)
        )

        # Heat Sources (urban concrete sensible heating + population density anthropogenic heating)
        heat_source = (
            getattr(config, "PDE_C_NDBI", 0.3) * torch.clamp(ndbi, min=0.0) +
            getattr(config, "PDE_C_POP", 0.2) * torch.clamp(pop, min=0.0)
        )

        T_ambient = getattr(config, "PDE_T_AMBIENT", 20.0)
        kappa = getattr(config, "PDE_KAPPA", 0.1)

        # Physics constraint: steady-state heat diffusion PDE residual
        # - kappa * Laplacian(T) + cooling_coeff * (T - T_ambient) = heat_source
        pde_residual = -kappa * laplacian + cooling_coeff * (T_pred - T_ambient) - heat_source
        if has_valid:
            loss_pde = torch.mean(pde_residual[valid_mask] ** 2)
        else:
            loss_pde = torch.tensor(0.0, device=T_pred.device)

        # 🔩 4. Soft-Threshold Physical Consistency Loss
        # Connects Continuous LST to Binary Hotspot Mask:
        # UHS represents pixels where LST > mean(LST) + 2*std(LST)
        # KEY FIX: Use the global city-wide threshold instead of local patch statistics
        global_mean = getattr(config, "GLOBAL_MEAN_LST", None)
        global_std  = getattr(config, "GLOBAL_STD_LST", None)
        
        if global_mean is not None and global_std is not None:
            soft_threshold = global_mean + 2.0 * global_std
        else:
            # Fallback to patch-level statistics
            mean_T = T_pred.mean(dim=(2, 3), keepdim=True)
            std_T  = T_pred.std(dim=(2, 3), keepdim=True) + 1e-6
            soft_threshold = mean_T + 2.0 * std_T

        # Soft physical probability of being a hotspot
        tau = 0.5  # Softness parameter
        y_prob_physical = torch.sigmoid((T_pred - soft_threshold) / tau)

        # Sigmoid predicted probability from model
        y_prob_pred = torch.sigmoid(y_logits)
        if has_valid:
            loss_consistency = F.mse_loss(y_prob_pred[valid_mask], y_prob_physical[valid_mask])
        else:
            loss_consistency = torch.tensor(0.0, device=T_pred.device)

        # Combine all losses
        weights = getattr(config, "PINN_WEIGHTS", {"lst_mse": 1.0, "pde_res": 0.5, "consistency": 1.0})
        total_loss = (
            loss_uhs +
            weights.get("lst_mse", 1.0) * loss_lst_mse +
            weights.get("pde_res", 0.5) * loss_pde +
            weights.get("consistency", 1.0) * loss_consistency
        )
        return total_loss


# ?????????????????????????????????????????????
#  Train / Eval for One Epoch
# ?????????????????????????????????????????????

def run_epoch(
    model:      nn.Module,
    loader:     torch.utils.data.DataLoader,
    criterion:  nn.Module,
    optimizer:  optim.Optimizer,
    device:     torch.device,
    training:   bool,
) -> dict:
    """
    Run one full epoch (train or eval).

    Returns
    -------
    dict with keys 'loss', 'dice', 'iou', 'accuracy'
    """
    model.train() if training else model.eval()
    context = torch.enable_grad() if training else torch.no_grad()

    total_loss = 0.0
    all_dice, all_iou, all_acc = [], [], []

    with context:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(X_batch)
            
            if isinstance(criterion, PI_Loss):
                loss = criterion(logits, y_batch, X_batch)
            else:
                loss = criterion(logits, y_batch)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()

            # Handle dual-output PINN tensor shape for metrics evaluation
            if logits.shape[1] == 2:
                probs = torch.sigmoid(logits[:, 1:2, :, :]).detach().cpu()
                y_cpu = y_batch[:, 0:1, :, :].detach().cpu()
            else:
                probs = torch.sigmoid(logits).detach().cpu()
                y_cpu = y_batch.detach().cpu()
            all_dice.append(dice_score(probs, y_cpu))
            all_iou.append(iou_score(probs, y_cpu))
            all_acc.append(pixel_accuracy(probs, y_cpu))

    n = len(loader)
    return {
        "loss":     total_loss / n,
        "dice":     float(np.mean(all_dice)),
        "iou":      float(np.mean(all_iou)),
        "accuracy": float(np.mean(all_acc)),
    }


# ?????????????????????????????????????????????
#  Data Loading
# ?????????????????????????????????????????????

def load_data(data_mode: str) -> dict:
    """Load synthetic or real data dict."""
    if data_mode == "synthetic":
        print("\n  Loading synthetic data …")
        # Auto-generate if needed
        if not os.path.exists(os.path.join(config.SYNTHETIC_DIR, "bands", "band_tir.npy")):
            print("  Synthetic data not found — generating now …")
            os.system(f"{sys.executable} generate_synthetic.py")
        return load_synthetic_data()

    # ?? Real GeoTIFF mode ????????????????????????????????????????
    from utils.data_io import load_geotiff
    print("\n  Loading real GeoTIFF data from data/raw/ …")
    raw = config.RAW_DIR

    def _load(name):
        for ext in [".tif", ".tiff", ".TIF", ".TIFF"]:
            p = os.path.join(raw, name + ext)
            if os.path.exists(p):
                arr, _ = load_geotiff(p)
                return arr
        raise FileNotFoundError(
            f"Could not find {name} with valid extension in {raw}.\n"
            "Place Landsat 8 band files (band_green, band_red, band_nir, "
            "band_swir1, band_tir) and auxiliary files (dem, population, lulc) "
            "in data/raw/ , or use --data synthetic."
        )

    def _exists(name):
        for ext in [".tif", ".tiff", ".TIF", ".TIFF"]:
            if os.path.exists(os.path.join(raw, name + ext)):
                return True
        return False

    return {
        "optical_bands": {
            "green": _load("band_green"),
            "red":   _load("band_red"),
            "nir":   _load("band_nir"),
            "swir1": _load("band_swir1"),
        },
        "thermal_dn":        _load("band_tir"),
        "dem":               _load("dem"),
        "population":        _load("population"),
        "lulc":              _load("lulc"),
        "lulc_future":       _load("lulc_future")   if _exists("lulc_future")  else None,
        "population_future": _load("population_future") if _exists("population_future") else None,
    }


# ?????????????????????????????????????????????
#  Main Training Loop
# ?????????????????????????????????????????????

def train(args: argparse.Namespace) -> None:
    config.make_output_dirs()
    set_seed(args.seed)
    device = config.DEVICE
    print(f"\n  UHSNet Training Pipeline")
    print(f"    Device : {device}")
    print(f"    Epochs : {args.epochs}")
    print(f"    Batch  : {args.batch}")
    print(f"    LR     : {args.lr}")

    # ?? 1. Load data ?????????????????????????????????????????????
    data = load_data(args.data)

    # ?? 2. Prepare features ??????????????????????????????????????
    print("\n  Computing indices + LST + UHS mask …")
    X, lst, uhs = prepare_feature_tensor(
        optical_bands=data["optical_bands"],
        thermal_dn=   data["thermal_dn"],
        dem=          data["dem"],
        population=   data["population"],
        lulc=         data["lulc"],
    )
    config.GLOBAL_MEAN_LST = float(np.nanmean(lst))
    config.GLOBAL_STD_LST  = float(np.nanstd(lst))
    print(f"  Global LST stats set: mean={config.GLOBAL_MEAN_LST:.2f}°C, std={config.GLOBAL_STD_LST:.2f}°C")
    print(f"  Feature tensor : {X.shape}")
    print(f"  UHS coverage   : {100.0 * uhs.sum() / uhs.size:.1f}%")

    # ?? 3. Save index / LST / UHS visualisations ?????????????????
    print("\n   Generating index + LST + UHS visualisations …")
    from utils.indices import compute_all_indices
    indices = compute_all_indices(data["optical_bands"])

    plot_all_indices(
        indices,
        out_path=os.path.join(config.INDICES_OUT_DIR, "all_indices.png"),
    )
    for name, arr in indices.items():
        from utils.visualization import plot_index
        plot_index(
            arr, title=name.upper(), cmap="RdYlGn",
            out_path=os.path.join(config.INDICES_OUT_DIR, f"{name}.png"),
        )
    plot_lst(lst, out_path=os.path.join(config.LST_OUT_DIR, "lst.png"))
    plot_uhs(uhs, background=lst, out_path=os.path.join(config.HOTSPOT_OUT_DIR, "uhs_current.png"))

    # ?? 4. Extract patches + build loaders ???????????????????????
    print("\n  Extracting patches …")
    # Stack target arrays if running PINN mode (UHS mask and LST continuous field)
    if getattr(config, "PINN_MODE", False):
        y_target = np.stack([uhs, lst], axis=0)  # Shape (2, H, W)
        X_patches, y_patches = extract_patches(
            X, y_target, patch=args.patch, stride=args.stride,
        )
    else:
        y_target = uhs
        X_patches, y_patches = extract_patches(
            X, y_target, patch=args.patch, stride=args.stride,
        )
    print(f"  Total patches  : {len(X_patches)}")

    train_loader, val_loader = build_dataloaders(
        X_patches, y_patches,
        batch_size=args.batch,
        num_workers=args.workers,
        seed=args.seed,
    )

    # ?? 5. Build model ???????????????????????????????????????????
    print("\n   Building UHSNet …")
    model = build_model(device=device)

    if getattr(config, "PINN_MODE", False):
        criterion = PI_Loss(alpha=0.5)
    else:
        criterion = DiceBCELoss(alpha=0.5)
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ?? 6. Training loop ??????????????????????????????????????????
    print("\n  Training …\n")
    best_val_dice   = 0.0
    patience_ctr    = 0
    history = {k: [] for k in [
        "train_loss", "val_loss",
        "train_dice", "val_dice",
        "train_iou",  "val_iou",
    ]}

    ckpt_path = os.path.join(config.CHECKPOINTS_DIR, "best_uhsnet.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        val_metrics   = run_epoch(model, val_loader,   criterion, optimizer, device, training=False)
        scheduler.step()

        # Log
        for split, m in [("train", train_metrics), ("val", val_metrics)]:
            for k in ["loss", "dice", "iou"]:
                history[f"{split}_{k}"].append(m[k])

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:3d}/{args.epochs}] "
            f"({elapsed:.1f}s)  "
            f"Train  loss={train_metrics['loss']:.4f}  "
            f"dice={train_metrics['dice']:.4f}  "
            f"iou={train_metrics['iou']:.4f}  |  "
            f"Val  loss={val_metrics['loss']:.4f}  "
            f"dice={val_metrics['dice']:.4f}  "
            f"iou={val_metrics['iou']:.4f}"
        )

        # ?? Checkpoint on best val Dice ???????????????????????????
        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            patience_ctr  = 0
            torch.save({
                "epoch":           epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state":  optimizer.state_dict(),
                "val_dice":         best_val_dice,
                "val_iou":          val_metrics["iou"],
                "lst_mean":         getattr(config, "GLOBAL_MEAN_LST", None),
                "lst_std":          getattr(config, "GLOBAL_STD_LST", None),
                "config": {
                    "in_channels":  config.NUM_CHANNELS,
                    "base_filters": config.MODEL_BASE_FILTERS,
                    "dropout_p":    config.DROPOUT_RATE,
                    "patch_size":   args.patch,
                },
            }, ckpt_path)
            print(f"   New best  val_dice={best_val_dice:.4f}  -> checkpoint saved")
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                print(f"\n?  Early stopping triggered after {args.patience} epochs without improvement.")
                break

    # ?? 7. Save training curves ???????????????????????????????????
    plot_training_curves(
        history,
        out_path=os.path.join(config.PLOTS_OUT_DIR, "training_curves.png"),
    )

    # Save history JSON
    hist_path = os.path.join(config.PLOTS_OUT_DIR, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Training complete!")
    print(f"    Best val Dice : {best_val_dice:.4f}")
    print(f"    Checkpoint    : {ckpt_path}")
    print(f"    Curves        : {config.PLOTS_OUT_DIR}")


# ?????????????????????????????????????????????
#  CLI
# ?????????????????????????????????????????????

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train UHSNet on UHS segmentation data")
    p.add_argument("--data",         type=str,   default="synthetic",
                   choices=["synthetic", "real"],
                   help="Data source: 'synthetic' (generated) or 'real' (data/raw/ GeoTIFFs)")
    p.add_argument("--epochs",       type=int,   default=config.NUM_EPOCHS)
    p.add_argument("--batch",        type=int,   default=config.BATCH_SIZE)
    p.add_argument("--workers",      type=int,   default=0,
                   help="Number of DataLoader workers (increase on HPC for speed)")
    p.add_argument("--lr",           type=float, default=config.LEARNING_RATE)
    p.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    p.add_argument("--patch",        type=int,   default=config.PATCH_SIZE)
    p.add_argument("--stride",       type=int,   default=config.PATCH_STRIDE)
    p.add_argument("--patience",     type=int,   default=config.EARLY_STOP_PAT)
    p.add_argument("--seed",         type=int,   default=config.SEED)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
