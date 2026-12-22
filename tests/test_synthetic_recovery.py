"""
tests/test_synthetic_recovery.py
End-to-end quantitative regression tests verifying Stages 1-4 invariants.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ART_DIR = Path("artifacts")


def test_stage1_modwt_preserves_tail_sample_size():
    """MODWT must retain far more 5% tail observations than decimated DWT at coarse scales."""
    comp = pd.read_csv(ART_DIR / "stage1_market_wavelet_comparison.csv")
    coarse = comp[comp["scale"].isin(["S4", "D4"])]
    assert (coarse["dwt_tail_5pct_n"] <= 20).all(), "Expected DWT tail starvation at S4/D4."
    assert (coarse["modwt_tail_5pct_n"] >= 150).all(), "MODWT should retain >= 150 tail obs."


def test_stage2_evt_pseudo_uniform_calibration():
    """Semi-parametric EVT marginals must map interior data to U(0, 1) moments."""
    for ds in ("synthetic", "market"):
        evt = pd.read_csv(ART_DIR / f"stage2_{ds}_evt_summary.csv")
        assert np.allclose(evt["u_mean"], 0.5, atol=0.01), f"{ds} pseudo-uniform mean drifted."
        assert np.allclose(
            evt["u_std"], 1.0 / np.sqrt(12.0), atol=0.01
        ), f"{ds} pseudo-uniform std drifted."


def test_stage3_synthetic_hf_lower_tail_asymmetry():
    """Synthetic HF band (Clayton ground truth) must exhibit strong lower > upper tail dependence."""
    pair = pd.read_csv(ART_DIR / "stage3_synthetic_pairwise_tail_dep.csv")
    hf = pair[pair["scale"] == "HF"]
    assert (hf["emp_lambda_L_5pct"] > hf["emp_lambda_U_5pct"] + 0.15).all(), (
        "Synthetic HF should recover strong lower-tail crash asymmetry."
    )


def test_stage3_market_rvine_beats_gaussian_all_scales():
    """On real market ETFs, RVine_4D must beat Gaussian_4D on AIC across every scale."""
    shoot = pd.read_csv(ART_DIR / "stage3_market_copula_shootout.csv")
    for scale in ("raw_z", "HF", "MF", "LF"):
        sub = shoot[shoot["scale"] == scale].set_index("family")
        assert sub.loc["RVine_4D", "aic"] < sub.loc["Gaussian_4D", "aic"], (
            f"RVine_4D failed to beat Gaussian_4D on AIC at scale {scale}."
        )


def test_stage4_market_99_var_rvine_passes_gaussian_fails():
    """At 99% Market VaR (raw_z), Gaussian_4D fails Kupiec while RVine_4D passes all tests."""
    bt = pd.read_csv(ART_DIR / "stage4_market_backtest_tests.csv")
    sub = bt[(bt["scale"] == "raw_z") & (bt["alpha"] == 0.01)].set_index("family")

    assert sub.loc["Gaussian_4D", "p_uc"] < 0.05, "Expected Gaussian_4D to fail 99% Kupiec POF."
    assert sub.loc["RVine_4D", "p_uc"] > 0.05, "Expected RVine_4D to pass 99% Kupiec POF."
    assert sub.loc["RVine_4D", "p_ind"] > 0.05, "Expected RVine_4D to pass Christoffersen Ind."
    assert sub.loc["RVine_4D", "p_cc"] > 0.05, "Expected RVine_4D to pass Conditional Coverage."
