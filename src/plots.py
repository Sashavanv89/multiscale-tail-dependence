"""
src/plots.py
Generates publication-grade diagnostic plots for all 4 stages into artifacts/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def make_plots(
    dataset: str,
    proc_dir: Path | str = "data/processed",
    art_dir: Path | str = "artifacts",
) -> None:
    """Build 3 core research figures for the given dataset."""
    proc_path = Path(proc_dir)
    art_path = Path(art_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    bands = pd.read_parquet(proc_path / f"{dataset}_wavelet_bands.parquet")
    pair_df = pd.read_csv(art_path / f"stage3_{dataset}_pairwise_tail_dep.csv")
    var_df = pd.read_parquet(proc_path / f"{dataset}_var_series.parquet")

    assets = list(bands["asset"].unique())
    a0 = assets[0]

    # 1. Raw vs MODWT bands + 10% POT tail cutoffs
    sub_b = bands[(bands["asset"] == a0) & (~bands["boundary_flag"])].copy()
    sub_b["date"] = pd.to_datetime(sub_b["date"])

    fig, axes = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    for ax, col in zip(axes, ["raw_z", "HF", "MF", "LF"]):
        y = sub_b[col].to_numpy()
        q_lo, q_hi = np.quantile(y, [0.10, 0.90])
        ax.plot(sub_b["date"], y, lw=0.7, color="#1f2937")
        ax.axhline(q_lo, color="#dc2626", ls="--", lw=0.9, label="10% POT cutoff")
        ax.axhline(q_hi, color="#2563eb", ls="--", lw=0.9, label="90% POT cutoff")
        ax.set_ylabel(col)
    axes[0].set_title(f"{dataset.upper()} — {a0} Standardized Innovations & MODWT Bands (Interior)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(art_path / f"fig1_{dataset}_wavelet_scales.png")
    plt.close(fig)

    # 2. Multi-scale pairwise lower-tail dependence heatmap (5% empirical)
    scales = ["raw_z", "HF", "MF", "LF"]
    pairs = [f"{assets[i]}-{assets[j]}" for i in range(len(assets)) for j in range(i + 1, len(assets))]
    mat = np.zeros((len(pairs), len(scales)))
    for r_i, p in enumerate(pairs):
        for c_i, s in enumerate(scales):
            val = pair_df.loc[(pair_df["pair"] == p) & (pair_df["scale"] == s), "emp_lambda_L_5pct"]
            mat[r_i, c_i] = float(val.iloc[0]) if len(val) else np.nan

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(0.55, float(np.nanmax(mat))))
    ax.set_xticks(range(len(scales)))
    ax.set_xticklabels(scales)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels(pairs)
    for r_i in range(len(pairs)):
        for c_i in range(len(scales)):
            ax.text(c_i, r_i, f"{mat[r_i, c_i]:.2f}", ha="center", va="center", color="#111827", fontsize=9)
    fig.colorbar(im, ax=ax, label="Empirical Lower Tail Dep (5%)")
    ax.set_title(f"{dataset.upper()} — Multi-Scale Crash Dependence Matrix")
    fig.tight_layout()
    fig.savefig(art_path / f"fig2_{dataset}_tail_heatmap.png")
    plt.close(fig)

    # 3. OOS 95% VaR exceedance timeline (raw_z: Gaussian_4D vs RVine_4D)
    sub_v = var_df[(var_df["scale"] == "raw_z") & (var_df["alpha"] == 0.05)].copy()
    sub_v["date"] = pd.to_datetime(sub_v["date"])

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    for ax, fam, color in zip(
        axes,
        ["Gaussian_4D", "RVine_4D"],
        ["#dc2626", "#0f766e"],
    ):
        d_f = sub_v[sub_v["family"] == fam].sort_values("date")
        ax.plot(d_f["date"], d_f["realized_loss"] * 100, lw=0.7, color="#374151", label="Realized Loss (%)")
        ax.plot(d_f["date"], d_f["var"] * 100, lw=1.0, color=color, label=f"{fam} 95% VaR")
        breaches = d_f[d_f["breach"]]
        ax.scatter(breaches["date"], breaches["realized_loss"] * 100, s=12, color="#b91c1c", zorder=5, label="Breach")
        ax.set_ylabel("Loss (%)")
        ax.set_title(f"{dataset.upper()} — OOS 95% VaR Backtest ({fam}, breaches={len(breaches)})")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(art_path / f"fig3_{dataset}_var95_backtest.png")
    plt.close(fig)
    print(f"[plots] Saved Stage 4 figures for {dataset} -> {art_path}")


if __name__ == "__main__":
    for ds in ("synthetic", "market"):
        make_plots(ds)
