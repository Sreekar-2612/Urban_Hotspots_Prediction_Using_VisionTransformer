"""
utils/metrics.py
================
Segmentation evaluation metrics for the UHS binary prediction task.

Functions
---------
dice_score(pred, target, thresh)         – Dice / F1 coefficient
iou_score(pred, target, thresh)          – Intersection-over-Union (Jaccard)
pixel_accuracy(pred, target, thresh)     – Overall pixel accuracy
compute_confusion_matrix(pred, target)   – 2x2 confusion matrix (TP/FP/TN/FN)
precision_recall_f1(pred, target)        – Precision, Recall, F1 together
"""

import numpy as np
import torch
from typing import Tuple, Union

_Array = Union[np.ndarray, torch.Tensor]


def _to_numpy(x: _Array) -> np.ndarray:
    """Convert tensor or array to float32 numpy."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _binarize(prob: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Apply threshold to probability map -> binary {0, 1}."""
    return (prob >= thresh).astype(np.float32)


# ?????????????????????????????????????????????
#  Dice Score
# ?????????????????????????????????????????????

def dice_score(
    pred:   _Array,
    target: _Array,
    thresh: float = 0.5,
    smooth: float = 1e-6,
) -> float:
    """
    Dice coefficient (F1 score for segmentation).

    Dice = 2 |P ? T| / (|P| + |T|)

    Parameters
    ----------
    pred   : prediction probabilities or logits   (any shape)
    target : ground-truth binary mask             (same shape)
    thresh : binarization threshold
    smooth : Laplace smoothing to avoid 0/0

    Returns
    -------
    dice : float in [0, 1]
    """
    pred   = _binarize(_to_numpy(pred), thresh).flatten()
    target = _binarize(_to_numpy(target), thresh).flatten()
    intersection = (pred * target).sum()
    return float((2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth))


# ?????????????????????????????????????????????
#  IoU Score
# ?????????????????????????????????????????????

def iou_score(
    pred:   _Array,
    target: _Array,
    thresh: float = 0.5,
    smooth: float = 1e-6,
) -> float:
    """
    Intersection-over-Union (Jaccard index).

    IoU = |P ? T| / |P ? T|

    Parameters
    ----------
    pred   : prediction probabilities or logits
    target : ground-truth binary mask
    thresh : binarization threshold
    smooth : Laplace smoothing

    Returns
    -------
    iou : float in [0, 1]
    """
    pred   = _binarize(_to_numpy(pred), thresh).flatten()
    target = _binarize(_to_numpy(target), thresh).flatten()
    intersection = (pred * target).sum()
    union        = pred.sum() + target.sum() - intersection
    return float((intersection + smooth) / (union + smooth))


# ?????????????????????????????????????????????
#  Pixel Accuracy
# ?????????????????????????????????????????????

def pixel_accuracy(
    pred:   _Array,
    target: _Array,
    thresh: float = 0.5,
) -> float:
    """
    Fraction of correctly classified pixels.

    Accuracy = (TP + TN) / (TP + TN + FP + FN)

    Parameters
    ----------
    pred   : prediction probabilities or logits
    target : ground-truth binary mask
    thresh : binarization threshold

    Returns
    -------
    accuracy : float in [0, 1]
    """
    pred   = _binarize(_to_numpy(pred), thresh).flatten()
    target = _binarize(_to_numpy(target), thresh).flatten()
    correct = (pred == target).sum()
    return float(correct / len(pred))


# ?????????????????????????????????????????????
#  Confusion Matrix
# ?????????????????????????????????????????????

def compute_confusion_matrix(
    pred:   _Array,
    target: _Array,
    thresh: float = 0.5,
) -> np.ndarray:
    """
    Compute 2x2 confusion matrix for binary segmentation.

    Layout:
        [[TN, FP],
         [FN, TP]]

    Parameters
    ----------
    pred   : prediction probabilities or logits
    target : ground-truth binary mask
    thresh : binarization threshold

    Returns
    -------
    cm : np.ndarray  shape (2, 2), dtype int64
    """
    pred   = _binarize(_to_numpy(pred), thresh).flatten().astype(int)
    target = _binarize(_to_numpy(target), thresh).flatten().astype(int)

    TP = int(((pred == 1) & (target == 1)).sum())
    TN = int(((pred == 0) & (target == 0)).sum())
    FP = int(((pred == 1) & (target == 0)).sum())
    FN = int(((pred == 0) & (target == 1)).sum())

    return np.array([[TN, FP], [FN, TP]], dtype=np.int64)


# ?????????????????????????????????????????????
#  Precision / Recall / F1
# ?????????????????????????????????????????????

def precision_recall_f1(
    pred:   _Array,
    target: _Array,
    thresh: float = 0.5,
    smooth: float = 1e-6,
) -> Tuple[float, float, float]:
    """
    Compute Precision, Recall, and F1 score.

    Precision = TP / (TP + FP)
    Recall    = TP / (TP + FN)
    F1        = 2 x Precision x Recall / (Precision + Recall)

    Returns
    -------
    (precision, recall, f1) : tuple of floats
    """
    cm = compute_confusion_matrix(pred, target, thresh)
    TN, FP = cm[0]
    FN, TP = cm[1]

    precision = (TP + smooth) / (TP + FP + smooth)
    recall    = (TP + smooth) / (TP + FN + smooth)
    f1        = 2 * precision * recall / (precision + recall + smooth)

    return float(precision), float(recall), float(f1)
