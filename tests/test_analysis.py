"""Tests for src/analysis.py (statistical helpers)."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    benjamini_hochberg,
    cohens_d,
    cramers_v,
    effect_label,
    rank_capture,
    roc_auc,
    stratified_folds,
    stratified_holdout_mask,
)


def test_benjamini_hochberg_matches_reference_values_and_preserves_order():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    q = benjamini_hochberg(p)
    # sorted p: 0.005, 0.01, 0.03, 0.04 -> adjusted 0.02, 0.02, 0.04, 0.04
    np.testing.assert_allclose(q, [0.02, 0.04, 0.04, 0.02], atol=1e-12)

    # Enforces monotonicity when a later raw adjusted value is smaller
    q2 = benjamini_hochberg([0.01, 0.02, 0.03])
    np.testing.assert_allclose(q2, [0.03, 0.03, 0.03], atol=1e-12)

    # Edge cases and invalid input
    np.testing.assert_allclose(benjamini_hochberg([]), [])
    np.testing.assert_allclose(benjamini_hochberg([0.04]), [0.04])
    with pytest.raises(ValueError):
        benjamini_hochberg([0.01, np.nan])
    with pytest.raises(ValueError):
        benjamini_hochberg([-0.1, 0.5])
    with pytest.raises(ValueError):
        benjamini_hochberg([0.1, 1.2])


def test_benjamini_hochberg_matches_statsmodels_on_a_twenty_two_predictor_family():
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(7)
    p = rng.uniform(0, 1, size=22)
    q = benjamini_hochberg(p)
    expected = multipletests(p, method="fdr_bh")[1]
    np.testing.assert_allclose(q, expected, atol=1e-12)
    assert ((q >= p - 1e-12) & (q <= 1)).all()


def test_roc_auc_known_cases():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    # One inversion out of 4 positive-negative pairs -> 0.75
    assert roc_auc([0, 1, 0, 1], [0.2, 0.9, 0.8, 0.7]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        roc_auc([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        roc_auc([0, 1], [0.2, np.nan])


def test_effect_labels_use_documented_cutoffs():
    assert effect_label(0.05, "v") == "Negligible"
    assert effect_label(0.15, "v") == "Small"
    assert effect_label(0.40, "v") == "Moderate"
    assert effect_label(0.55, "v") == "Large"
    assert effect_label(-0.10, "d") == "Negligible"
    assert effect_label(0.45, "d") == "Small"
    assert effect_label(-0.60, "rb") == "Moderate"
    assert effect_label(0.90, "d") == "Large"
    with pytest.raises(ValueError):
        effect_label(0.2, "unknown")


def test_cramers_v_and_cohens_d_simple_values():
    x = ["a", "a", "b", "b"]
    y = [0, 0, 1, 1]
    chi2, dof, p, v = cramers_v(x, y)
    # chi2_contingency applies Yates' continuity correction by default for 2x2
    assert chi2 == pytest.approx(1.0)
    assert dof == 1
    assert p == pytest.approx(0.31731050786291415)
    assert v == pytest.approx(0.5)

    # Larger table has no Yates correction
    chi2_big, dof_big, p_big, v_big = cramers_v(
        ["a", "a", "b", "b", "c", "c"], [0, 0, 0, 1, 1, 1]
    )
    assert chi2_big == pytest.approx(4.0)
    assert dof_big == 2
    assert p_big == pytest.approx(0.1353352832366127)
    assert v_big == pytest.approx(np.sqrt(2 / 3))

    d = cohens_d([10, 12, 14], [6, 8, 10])
    assert d == pytest.approx(2.0)
    with pytest.raises(ValueError):
        cohens_d([1], [2, 3])


def test_stratified_holdout_and_folds_preserve_class_balance_deterministically():
    y = np.array([0] * 800 + [1] * 200)
    mask1 = stratified_holdout_mask(y, test_size=0.2, seed=42)
    mask2 = stratified_holdout_mask(y, test_size=0.2, seed=42)
    np.testing.assert_array_equal(mask1, mask2)
    assert mask1.sum() == 200
    assert y[mask1].sum() == 40
    assert not mask1.all() and mask1.any()

    folds1 = stratified_folds(y, n_splits=5, seed=42)
    folds2 = stratified_folds(y, n_splits=5, seed=42)
    np.testing.assert_array_equal(folds1, folds2)
    assert set(folds1) == {0, 1, 2, 3, 4}
    for fold in range(5):
        assert y[folds1 == fold].sum() == 40  # each fold holds 20% of positives
        assert (folds1 == fold).sum() == 200


def test_rank_capture_metrics():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7, 0.4, 0.5, 0.6, 0.05])
    top20 = rank_capture(y, scores, 0.2)  # top 2 scores = both positives
    assert top20["n_targeted"] == 2
    assert top20["captured"] == 2
    assert top20["total_positives"] == 4
    assert top20["capture_pct"] == pytest.approx(50.0)
    assert top20["precision_pct"] == pytest.approx(100.0)
    assert top20["lift"] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        rank_capture(y, scores, 0.0)
