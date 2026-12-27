"""
Shared statistical helpers for the Telco Customer Churn analysis.

Includes effect sizes, Benjamini-Hochberg FDR correction, rank-based ROC AUC,
deterministic stratified splits and top-of-ranking capture metrics.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, int, float, float]:
    """Chi-square test of independence and Cramér's V for two categorical series."""
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = chi2_contingency(ct)
    n = int(ct.to_numpy().sum())
    v = math.sqrt((chi2 / n) / min(ct.shape[0] - 1, ct.shape[1] - 1))
    return float(chi2), int(dof), float(p), float(v)


def cohens_d(a: Iterable[float], b: Iterable[float]) -> float:
    """Pooled-SD Cohen's d for the difference in means (a - b)."""
    a = pd.Series(a, dtype=float).dropna()
    b = pd.Series(b, dtype=float).dropna()
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        raise ValueError("Cohen's d needs at least two observations per group")
    pooled = math.sqrt(
        ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    )
    if pooled == 0:
        raise ValueError("Cohen's d is undefined when the pooled SD is zero")
    return float((a.mean() - b.mean()) / pooled)


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """
    Benjamini-Hochberg (FDR) adjusted p-values (q-values).

    Preserves the input order and enforces monotonicity of the adjusted values.
    Works for any family size (including zero or one p-value).
    """
    p = np.asarray(list(p_values), dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if len(p) == 0:
        return p.copy()
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("p-values must be between 0 and 1 and non-missing")

    n = len(p)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    out = np.empty(n, dtype=float)
    out[order] = adjusted
    return out


def effect_label(value: float, kind: str = "d") -> str:
    """
    Conventional magnitude label for an effect size.

    kind='v'  -> Cramér's V cut-offs 0.10 / 0.30 / 0.50
    kind='d'  -> Cohen's d or rank-biserial cut-offs 0.20 / 0.50 / 0.80
    """
    magnitude = abs(float(value))
    if kind == "v":
        cuts = (0.10, 0.30, 0.50)
    elif kind in {"d", "rb"}:
        cuts = (0.20, 0.50, 0.80)
    else:
        raise ValueError(f"Unknown effect-size kind: {kind!r}")
    if magnitude < cuts[0]:
        return "Negligible"
    if magnitude < cuts[1]:
        return "Small"
    if magnitude < cuts[2]:
        return "Moderate"
    return "Large"


def roc_auc(y_true: Iterable[int], score: Iterable[float]) -> float:
    """Rank-based ROC AUC (equivalent to the Mann-Whitney statistic)."""
    y_true = np.asarray(y_true)
    score = np.asarray(score, dtype=float)
    if len(y_true) != len(score):
        raise ValueError("y_true and score must have the same length")
    if np.isnan(score).any():
        raise ValueError("score contains missing values")
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC needs both classes")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def stratified_holdout_mask(
    y: Iterable[int], test_size: float = 0.2, seed: int = 42
) -> np.ndarray:
    """Boolean test mask for a deterministic stratified train/test split."""
    y_arr = np.asarray(y)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(seed)
    test_mask = np.zeros(len(y_arr), dtype=bool)
    for cls in sorted(np.unique(y_arr)):
        cls_idx = np.flatnonzero(y_arr == cls)
        permuted = rng.permutation(cls_idx)
        n_test = int(round(test_size * len(permuted)))
        test_mask[permuted[:n_test]] = True
    return test_mask


def stratified_folds(
    y: Iterable[int], n_splits: int = 5, seed: int = 42
) -> np.ndarray:
    """Fold assignment per row for deterministic stratified K-fold CV."""
    y_arr = np.asarray(y)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y_arr), dtype=int)
    for cls in sorted(np.unique(y_arr)):
        cls_idx = np.flatnonzero(y_arr == cls)
        permuted = rng.permutation(cls_idx)
        folds[permuted] = np.arange(len(permuted)) % n_splits
    return folds


def rank_capture(
    y_true: Iterable[int], scores: Iterable[float], fraction: float
) -> dict:
    """
    Targeting metrics when the top `fraction` of customers by score is selected.

    Returns the number targeted, how many positives were captured, capture rate,
    precision and lift over the base rate.
    """
    y_arr = np.asarray(y_true)
    score_arr = np.asarray(scores, dtype=float)
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    n = len(y_arr)
    k = int(round(fraction * n))
    total_pos = int((y_arr == 1).sum())
    if k == 0 or total_pos == 0 or total_pos == n:
        return {
            "fraction": float(fraction),
            "n_targeted": int(k),
            "captured": 0,
            "total_positives": int(total_pos),
            "capture_pct": float("nan"),
            "precision_pct": float("nan"),
            "lift": float("nan"),
        }
    order = np.argsort(-score_arr, kind="mergesort")[:k]
    captured = int((y_arr[order] == 1).sum())
    base_rate = total_pos / n
    precision = captured / k
    return {
        "fraction": float(fraction),
        "n_targeted": int(k),
        "captured": captured,
        "total_positives": total_pos,
        "capture_pct": captured / total_pos * 100,
        "precision_pct": precision * 100,
        "lift": precision / base_rate,
    }
