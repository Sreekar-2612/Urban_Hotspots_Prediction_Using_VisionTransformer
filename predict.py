"""
predict.py
==========
Inference pipeline for UHSNet.

Generates current and/or future Urban Hot Spot predictions
from a saved model checkpoint.

Usage
-----
    # Predict on current synthetic data:
    python predict.py

    # Predict future UHS from projected LULC + population:
    python predict.py --mode future

    # Use a specific checkpoint:
    python predict.py --checkpoint models/checkpoints/best_uhsnet.pt

    # Slide over a full scene (no patch argument needed for predict):
    python predict.py --mode both

Outputs (saved to outputs/predictions/)
----------------------------------------
    current_uhs_pred.png      – predicted current UHS probability map
    current_uhs_binary.png    – thresholded binary mask
    future_uhs_pred.png       – predicted future UHS (if mode=future or both)
    uhs_change_map.png        – spatial change visualization
    metrics.json              – Dice/IoU vs. ground truth (if available)
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from model   import build_model, UHSNet
from dataset import prepare_feature_tensor, load_synthetic_data, extract_patches
from utils.metrics       import dice_score, iou_score, pixel_accuracy, compute_confusion_matrix
from utils.visualization import (
    plot_uhs, plot_side_by_side, plot_uhs_change, plot_confusion_matrix,
    save_figure,
)
from utils.hotspot import compute_uhs_change
from utils.data_io import save_geotiff
from scipy.ndimage import gaussian_filter as _gf


# ?????????????????????????????????????????????
#  Checkpoint Loading
# ?????????????????????????????????????????????

def load_checkpoint(ckpt_path: str, device: torch.device) -> tuple:
    """Load a UHSNet from a saved checkpoint."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run  python train.py  first to train the model."
        )
    ckpt  = torch.load(ckpt_path, map_location=device)
    cfg   = ckpt.get("config", {})
    model = build_model(
        in_channels  = cfg.get("in_channels",  config.NUM_CHANNELS),
        base_filters = cfg.get("base_filters", config.MODEL_BASE_FILTERS),
        dropout_p    = cfg.get("dropout_p",    config.DROPOUT_RATE),
        device       = device,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    epoch     = ckpt.get("epoch", "?")
    val_dice  = ckpt.get("val_dice", float("nan"))
    lst_mean  = ckpt.get("lst_mean", None)
    lst_std   = ckpt.get("lst_std", None)
    print(f"  [ckpt] Loaded  epoch={epoch}  val_dice={val_dice:.4f}  lst_mean={lst_mean}  lst_std={lst_std}")
    return model, lst_mean, lst_std


# ?????????????????????????????????????????????
#  Sliding Window Inference on Full Scene
# ?????????????????????????????????????????????

def predict_full_scene(
    model:       UHSNet,
    X:           np.ndarray,       # (C, H, W)
    device:      torch.device,
    patch:       int = config.PATCH_SIZE,
    stride:      int = config.PATCH_STRIDE,
    threshold:   float = 0.5,
    batch_size:  int = 32,
) -> tuple:
    """
    Run sliding-window inference over a full-scene feature tensor.

    Overlapping patch predictions are averaged (soft voting).

    Parameters
    ----------
    model     : trained UHSNet
    X         : (C, H, W) float32 feature tensor
    device    : torch device
    patch     : tile size (must match training config)
    stride    : sliding window stride (smaller = smoother output)
    threshold : binarization threshold for probability map

    Returns
    -------
    tuple of (pred_binary, prob_avg, temp_avg)
    """
    C, H, W = X.shape
    prob_sum   = np.zeros((H, W), dtype=np.float64)
    temp_sum   = np.zeros((H, W), dtype=np.float64)
    count_map  = np.zeros((H, W), dtype=np.float64)

    r_steps = list(range(0, H - patch + 1, stride))
    c_steps = list(range(0, W - patch + 1, stride))
    total_patches = len(r_steps) * len(c_steps)
    
    from tqdm import tqdm
    pbar = tqdm(total=total_patches, desc="  [inference]")

    model.eval()
    
    def process_batch(b_tiles, b_coords):
        t_in = torch.from_numpy(np.stack(b_tiles, axis=0)).to(device) # (B, C, P, P)
        logit = model(t_in)                                           # (B, C_out, P, P)
        
        if logit.shape[1] == 2:
            t_preds = logit[:, 0, :, :].cpu().numpy()
            probs   = torch.sigmoid(logit[:, 1, :, :]).cpu().numpy()
        else:
            t_preds = np.zeros((logit.shape[0], patch, patch), dtype=np.float64)
            probs   = torch.sigmoid(logit).squeeze(1).cpu().numpy()
            
        for idx, (r, c) in enumerate(b_coords):
            prob_sum [r:r + patch, c:c + patch] += probs[idx]
            temp_sum [r:r + patch, c:c + patch] += t_preds[idx]
            count_map[r:r + patch, c:c + patch] += 1.0
            pbar.update(1)

    batch_tiles = []
    batch_coords = []

    with torch.no_grad():
        for r in r_steps:
            for c in c_steps:
                tile  = X[:, r:r + patch, c:c + patch]
                batch_tiles.append(tile)
                batch_coords.append((r, c))
                
                if len(batch_tiles) == batch_size:
                    process_batch(batch_tiles, batch_coords)
                    batch_tiles = []
                    batch_coords = []
                    
        if len(batch_tiles) > 0:
            process_batch(batch_tiles, batch_coords)
                
    pbar.close()

    # Handle borders (count_map == 0)
    count_map = np.where(count_map == 0, 1.0, count_map)
    prob_avg  = (prob_sum / count_map).astype(np.float32)
    temp_avg  = (temp_sum / count_map).astype(np.float32)

    return (prob_avg >= threshold).astype(np.uint8), prob_avg, temp_avg


# ?????????????????????????????????????????????
#  Prediction Modes
# ?????????????????????????????????????????????

def predict_current(
    model:   UHSNet,
    data:    dict,
    device:  torch.device,
    args:    argparse.Namespace,
) -> tuple:
    """Predict UHS for current (present) conditions."""
    print("\n  Preparing CURRENT feature tensor …")
    X, lst_cur, uhs_gt = prepare_feature_tensor(
        optical_bands = data["optical_bands"],
        thermal_dn    = data["thermal_dn"],
        dem           = data["dem"],
        population    = data["population"],
        lulc          = data["lulc"],
    )
    print(f"  Feature shape : {X.shape}")
    print(f"  GT UHS cov.   : {100.0 * uhs_gt.sum() / uhs_gt.size:.1f}%")

    print("\n  Running sliding-window inference (current) …")
    pred_binary, pred_prob, pred_temp = predict_full_scene(
        model, X, device,
        patch=args.patch, stride=args.stride, threshold=args.threshold,
        batch_size=getattr(args, "batch", 32)
    )
    print(f"  Pred UHS cov. : {100.0 * pred_binary.sum() / pred_binary.size:.1f}%")

    return X, lst_cur, uhs_gt, pred_binary, pred_prob, pred_temp


# ─────────────────────────────────────────────────────────────────────────────
#  Physics-based Future Band Projection
# ─────────────────────────────────────────────────────────────────────────────

def project_future_bands(
    optical_bands: dict,
    thermal_dn:    np.ndarray,
    lulc_current:  np.ndarray,
    lulc_future:   np.ndarray,
    tir_boost_per_class: float = 3000.0,
    blur_sigma:    float = 15.0,
) -> tuple:
    """
    Simulate how LULC-driven urbanisation changes spectral bands.

    Physical rationale
    ------------------
    Urban surfaces have:
      - Higher thermal emission -> higher TIR DN  (Urban Heat Island)
      - Lower NIR reflectance   -> less vegetation
      - Higher SWIR1            -> more impervious surface
      - Higher RED / lower GREEN (more bare soil / concrete)

    Only *newly urbanised* pixels (lulc_current < 5, lulc_future >= 5)
    and *densified* pixels (5 -> 6) are adjusted.  A Gaussian blur
    spreads the thermal effect spatially, mimicking advection.

    Parameters
    ----------
    optical_bands       : dict of (H,W) arrays: 'green','red','nir','swir1'
    thermal_dn          : (H,W) current thermal DN
    lulc_current        : (H,W) current LULC class integers
    lulc_future         : (H,W) projected LULC class integers
    tir_boost_per_class : DN increase per LULC class step toward urban
    blur_sigma          : Gaussian blur sigma for thermal spread [pixels]

    Returns
    -------
    proj_bands  : dict  projected optical bands
    proj_tir    : (H,W) projected thermal DN
    """
    lulc_cur = lulc_current.astype(np.float32)
    lulc_fut = lulc_future.astype(np.float32)

    # LULC class delta: positive where urbanisation increases
    delta = np.clip(lulc_fut - lulc_cur, 0.0, None)  # only forward changes

    # ---- Thermal band projection ----------------------------------------
    # Each LULC class step toward urban (e.g. 3->5 = delta 2) adds heat
    tir_delta = delta * tir_boost_per_class
    # Spatially spread heat with Gaussian blur (advection / conduction proxy)
    tir_delta_spread = _gf(tir_delta, sigma=blur_sigma)
    proj_tir = np.clip(thermal_dn + tir_delta_spread, 15000, 32000).astype(np.float32)

    # ---- Optical band projection ----------------------------------------
    # Mask of pixels that become urban (any class -> 5 or 6)
    new_urban  = ((lulc_future >= 5) & (lulc_current < 5)).astype(np.float32)
    densified  = ((lulc_future == 6) & (lulc_current == 5)).astype(np.float32)
    urban_mask = np.clip(new_urban + densified * 0.5, 0.0, 1.0)
    smooth_mask = _gf(urban_mask, sigma=4.0)

    proj_bands = {}
    for key, arr in optical_bands.items():
        arr = arr.astype(np.float32)
        if key == "nir":
            # NIR drops as vegetation is replaced
            proj_bands[key] = np.clip(arr - 0.12 * smooth_mask, 0.01, 1.0)
        elif key == "swir1":
            # SWIR1 rises with impervious surfaces
            proj_bands[key] = np.clip(arr + 0.12 * smooth_mask, 0.01, 1.0)
        elif key == "red":
            # RED slightly increases (less chlorophyll)
            proj_bands[key] = np.clip(arr + 0.04 * smooth_mask, 0.01, 1.0)
        elif key == "green":
            # GREEN slightly decreases
            proj_bands[key] = np.clip(arr - 0.02 * smooth_mask, 0.01, 1.0)
        else:
            proj_bands[key] = arr

    newly_urban_pct = 100.0 * new_urban.sum() / new_urban.size
    mean_tir_boost  = float(tir_delta_spread[tir_delta_spread > 0].mean()) \
                      if tir_delta_spread.max() > 0 else 0.0
    print(f"  [future] New urban pixels  : {newly_urban_pct:.1f}% of scene")
    print(f"  [future] Mean TIR boost    : +{mean_tir_boost:.0f} DN")
    print(f"  [future] NIR decrease zone : {100.0*smooth_mask.mean():.1f}% (weighted avg)")

    return proj_bands, proj_tir


def predict_future(
    model:   UHSNet,
    data:    dict,
    device:  torch.device,
    args:    argparse.Namespace,
) -> tuple:
    """
    Predict UHS for projected FUTURE conditions.

    Projects thermal and optical bands from LULC change to simulate
    urban heat island intensification before computing LST + features.
    """
    if data.get("lulc_future") is None or data.get("population_future") is None:
        print("  [WARN] Future projection data not found — using current data as proxy.")
        data["lulc_future"]       = data["lulc"]
        data["population_future"] = data["population"]

    print("\n  Projecting future bands from LULC change ...")
    proj_bands, proj_tir = project_future_bands(
        optical_bands = data["optical_bands"],
        thermal_dn    = data["thermal_dn"],
        lulc_current  = data["lulc"],
        lulc_future   = data["lulc_future"],
    )

    print("  Preparing FUTURE feature tensor (projected bands + LULC + population) ...")
    X_fut, lst_fut, _ = prepare_feature_tensor(
        optical_bands = proj_bands,
        thermal_dn    = proj_tir,
        dem           = data["dem"],
        population    = data["population_future"],
        lulc          = data["lulc_future"],
    )
    print(f"  Future LST mean : {lst_fut.mean():.2f} C")
    print(f"  Future LST std  : {lst_fut.std():.2f} C")

    # ------------------------------------------------------------------
    # Future UHS = threshold on projected LST (paper method)
    # ------------------------------------------------------------------
    from utils.hotspot import generate_uhs_mask as _uhs_threshold
    
    if getattr(args, "threshold_mode", "baseline") == "baseline" and getattr(config, "GLOBAL_MEAN_LST", None) is not None:
        mean_val = config.GLOBAL_MEAN_LST
        std_val  = config.GLOBAL_STD_LST
        abs_threshold = mean_val + config.UHS_THRESHOLD_SIGMA * std_val
        print(f"  [future] Using baseline threshold of {abs_threshold:.2f}°C (mean={mean_val:.2f}, std={std_val:.2f})")
        fut_threshold_binary = (lst_fut > abs_threshold).astype(np.uint8)
        fut_threshold_binary[np.isnan(lst_fut)] = 0
    else:
        print("  [future] Using relative threshold (recalculated on future LST)")
        fut_threshold_binary = _uhs_threshold(lst_fut, sigma=config.UHS_THRESHOLD_SIGMA)

    # Also run the CNN on the future feature tensor (for comparison / overlay)
    print("\n  Running CNN inference on future feature tensor ...")
    fut_cnn_binary, fut_prob, fut_temp = predict_full_scene(
        model, X_fut, device,
        patch=args.patch, stride=args.stride, threshold=args.threshold,
        batch_size=getattr(args, "batch", 32)
    )

    # Final future mask = union of threshold-mask and CNN mask
    # This combines the physics projection with CNN spatial pattern knowledge
    fut_binary = np.clip(fut_threshold_binary + fut_cnn_binary, 0, 1).astype(np.uint8)

    print(f"  Future threshold UHS cov.  : {100.0 * fut_threshold_binary.sum() / fut_threshold_binary.size:.1f}%")
    print(f"  Future CNN UHS cov.        : {100.0 * fut_cnn_binary.sum() / fut_cnn_binary.size:.1f}%")
    print(f"  Future combined UHS cov.   : {100.0 * fut_binary.sum() / fut_binary.size:.1f}%")

    return X_fut, lst_fut, fut_binary, fut_prob, fut_temp



# ?????????????????????????????????????????????
#  Metrics Computation & Report
# ?????????????????????????????????????????????

def evaluate_and_report(
    pred:   np.ndarray,
    target: np.ndarray,
    label:  str,
    out_dir: str,
) -> dict:
    """Compute metrics and save confusion matrix."""
    d    = dice_score(pred, target)
    iou  = iou_score(pred, target)
    acc  = pixel_accuracy(pred, target)
    cm   = compute_confusion_matrix(pred, target)

    print(f"\n    {label} Metrics")
    print(f"       Dice / F1 : {d:.4f}")
    print(f"       IoU       : {iou:.4f}")
    print(f"       Accuracy  : {acc:.4f}")

    plot_confusion_matrix(
        cm,
        out_path=os.path.join(out_dir, f"confusion_matrix_{label.lower().replace(' ','_')}.png"),
    )
    return {"dice": d, "iou": iou, "accuracy": acc}


# ?????????????????????????????????????????????
#  Main
# ?????????????????????????????????????????????

def predict(args: argparse.Namespace) -> None:
    config.make_output_dirs()
    device = config.DEVICE
    out    = config.PRED_OUT_DIR

    print(f"\n  UHSNet Inference Pipeline")
    print(f"    Mode   : {args.mode}")
    print(f"    Device : {device}")

    # ?? Load model ???????????????????????????????????????????????
    model, lst_mean, lst_std = load_checkpoint(args.checkpoint, device)
    if lst_mean is not None:
        config.GLOBAL_MEAN_LST = lst_mean
    if lst_std is not None:
        config.GLOBAL_STD_LST = lst_std

    # ?? Load data ????????????????????????????????????????????????
    data = load_synthetic_data() if args.data == "synthetic" else \
        __import__("train").load_data("real")

    all_metrics = {}

    # ?? Current prediction ???????????????????????????????????????
    if args.mode in ("current", "both"):
        X, lst, uhs_gt, pred_cur, prob_cur, pred_temp = predict_current(model, data, device, args)

        # Visualise
        plot_uhs(pred_cur, background=lst,
                 out_path=os.path.join(out, "current_uhs_binary.png"),
                 title="Predicted Current UHS")
        plot_uhs(prob_cur, background=lst,
                 out_path=os.path.join(out, "current_uhs_prob.png"),
                 title="UHS Probability Map (Current)")
                 
        if getattr(config, "PINN_MODE", False) and pred_temp is not None:
            from utils.visualization import plot_lst
            plot_lst(pred_temp, out_path=os.path.join(out, "predicted_lst.png"))
            print(f"    Predicted continuous LST map saved -> {os.path.join(out, 'predicted_lst.png')}")

        # Metrics vs. ground truth
        cur_metrics = evaluate_and_report(pred_cur, uhs_gt, "Current UHS", out)
        all_metrics["current"] = cur_metrics

    # ?? Future prediction ????????????????????????????????????????
    if args.mode in ("future", "both"):
        X_fut, lst_fut, pred_fut, prob_fut, fut_temp = predict_future(model, data, device, args)

        plot_uhs(pred_fut, background=lst_fut,
                 out_path=os.path.join(out, "future_uhs_binary.png"),
                 title="Predicted Future UHS")
                 
        if getattr(config, "PINN_MODE", False) and fut_temp is not None:
            from utils.visualization import plot_lst
            plot_lst(fut_temp, out_path=os.path.join(out, "predicted_lst_future.png"))
            print(f"    Predicted future continuous LST map saved -> {os.path.join(out, 'predicted_lst_future.png')}")

    # ?? Side-by-side + change map ?????????????????????????????????
    if args.mode == "both":
        plot_side_by_side(
            pred_cur, pred_fut,
            background=lst,
            out_path=os.path.join(out, "uhs_current_vs_future.png"),
        )
        change = compute_uhs_change(pred_cur, pred_fut)
        plot_uhs_change(change, out_path=os.path.join(out, "uhs_change_map.png"))
        all_metrics["expansion_pct"] = change["expansion_pct"]
        print(f"\n    UHS area change : {change['expansion_pct']:+.1f}%")

    # 🔍 Save metrics JSON ────────────────────────────────────────
    if all_metrics:
        m_path = os.path.join(out, "metrics.json")
        with open(m_path, "w") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"\n    Metrics saved -> {m_path}")

    print(f"\n  Inference complete — outputs in: {out}")

    # ─────────────────────────────────────────────────────────────
    #  Automatically display the output image(s) on personal laptop
    # ─────────────────────────────────────────────────────────────
    if getattr(args, "show", True):
        import platform
        # Select the most summary/comprehensive image based on the mode
        img_to_open = None
        if args.mode == "both":
            img_to_open = os.path.join(out, "uhs_current_vs_future.png")
        elif args.mode == "current":
            img_to_open = os.path.join(out, "current_uhs_binary.png")
        elif args.mode == "future":
            img_to_open = os.path.join(out, "future_uhs_binary.png")

        if img_to_open and os.path.exists(img_to_open):
            print(f"\n  Automatically opening summary visualization: {img_to_open}")
            try:
                if platform.system() == "Windows":
                    os.startfile(img_to_open)
                elif platform.system() == "Darwin":  # macOS
                    import subprocess
                    subprocess.call(["open", img_to_open])
                else:  # Linux
                    import subprocess
                    # Run xdg-open in the background so it doesn't block
                    subprocess.Popen(["xdg-open", img_to_open], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as e:
                print(f"  [info] Saved plot file successfully, but could not auto-open: {e}")


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="UHSNet Inference / Prediction")
    p.add_argument("--mode",       type=str, default="both",
                   choices=["current", "future", "both"],
                   help="Prediction mode")
    p.add_argument("--data",       type=str, default="synthetic",
                   choices=["synthetic", "real"])
    p.add_argument("--checkpoint", type=str,
                   default=os.path.join(config.CHECKPOINTS_DIR, "best_uhsnet.pt"))
    p.add_argument("--patch",      type=int,   default=config.PATCH_SIZE)
    p.add_argument("--stride",     type=int,   default=16,
                   help="Inference stride (smaller = smoother, slower)")
    p.add_argument("--threshold",  type=float, default=0.5,
                   help="Probability threshold for binary UHS prediction")
    p.add_argument("--threshold-mode", type=str, default="baseline",
                   choices=["baseline", "relative"],
                   help="Future hotspot threshold mode ('baseline' or 'relative')")
    p.add_argument("--batch",      type=int,   default=32,
                   help="Batch size for sliding-window inference")
    p.add_argument("--show",       action="store_true",
                   help="Automatically open the prediction plots on the screen")
    return p.parse_args()


if __name__ == "__main__":
    predict(parse_args())

