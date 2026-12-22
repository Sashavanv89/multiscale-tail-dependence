"""
src/stage1_garch_wavelets.py
Stage 1: AR(1)-GARCH(1,1) filtering + Multi-Scale Wavelet Decomposition (DWT vs MODWT/SWT).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox

WAVELET = "sym4"
LEVEL = 4
TAIL_ALPHA = 0.05


def filter_ar1_garch11(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit univariate AR(1)-GARCH(1,1)-t to each asset column."""
    resid_dict: dict[str, pd.Series] = {}
    vol_dict: dict[str, pd.Series] = {}
    diag_rows: list[dict[str, float | str]] = []

    for col in returns.columns:
        y = returns[col].dropna()
        am = arch_model(
            y * 100.0,
            mean="AR",
            lags=1,
            vol="GARCH",
            p=1,
            q=1,
            dist="t",
            rescale=False,
        )
        res = am.fit(disp="off", show_warning=False)

        z = res.std_resid.dropna()
        sigma = (res.conditional_volatility / 100.0).reindex(z.index)

        y_aligned = y.reindex(z.index)
        lb_raw_p = float(acorr_ljungbox(y_aligned**2, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
        lb_z_p = float(acorr_ljungbox(z**2, lags=[10], return_df=True)["lb_pvalue"].iloc[0])

        alpha1 = float(res.params.get("alpha[1]", np.nan))
        beta1 = float(res.params.get("beta[1]", np.nan))

        resid_dict[col] = z
        vol_dict[col] = sigma
        diag_rows.append(
            {
                "asset": col,
                "n_obs": int(len(z)),
                "omega_pct2": round(float(res.params.get("omega", np.nan)), 5),
                "alpha1": round(alpha1, 4),
                "beta1": round(beta1, 4),
                "persistence": round(alpha1 + beta1, 4),
                "t_df_nu": round(float(res.params.get("nu", np.nan)), 2),
                "lb10_raw_sq_p": round(lb_raw_p, 6),
                "lb10_resid_sq_p": round(lb_z_p, 4),
            }
        )

    std_resid = pd.DataFrame(resid_dict).dropna(how="any")
    cond_vol = pd.DataFrame(vol_dict).reindex(std_resid.index)
    diag_df = pd.DataFrame(diag_rows)
    return std_resid, cond_vol, diag_df


def _effective_filter_span(wavelet: str, level: int) -> int:
    """Percival & Walden boundary filter width L_j = (2^j - 1)(L - 1) + 1."""
    filter_len = pywt.Wavelet(wavelet).dec_len
    return (2**level - 1) * (filter_len - 1) + 1


def _pad_for_swt(x: np.ndarray, wavelet: str, level: int) -> tuple[np.ndarray, int, int]:
    """Symmetrically reflect-pad 1D array on both ends by >= L_J and round to multiple of 2^J."""
    n = len(x)
    l_max = _effective_filter_span(wavelet, level)
    if n <= l_max:
        raise ValueError(f"Series length {n} must exceed max filter span {l_max}.")

    pad_left = l_max
    mult = 2**level
    min_total = pad_left + n + l_max
    total_len = int(np.ceil(min_total / mult) * mult)
    pad_right = total_len - pad_left - n

    x_pad = np.pad(x, (pad_left, pad_right), mode="reflect")
    return x_pad, pad_left, pad_right


def decompose_wavelets(
    std_resid: pd.DataFrame,
    wavelet: str = WAVELET,
    level: int = LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decompose each standardized residual series with DWT, MODWT/SWT, and MODWT-MRA."""
    n = len(std_resid)
    l_max = _effective_filter_span(wavelet, level)
    boundary_flag = np.zeros(n, dtype=bool)
    boundary_flag[:l_max] = True
    boundary_flag[-l_max:] = True

    scale_names = [f"S{level}"] + [f"D{j}" for j in range(level, 0, -1)]
    band_horizons = {
        "D1": "2-4d (HF)",
        "D2": "4-8d (HF)",
        "D3": "8-16d (MF)",
        "D4": "16-32d (MF)",
        f"S{level}": ">32d (LF)",
    }

    band_frames: list[pd.DataFrame] = []
    comp_rows: list[dict[str, float | int | str]] = []

    for col in std_resid.columns:
        x = std_resid[col].to_numpy(dtype=float, copy=True)

        dwt_coeffs = pywt.wavedec(x, wavelet=wavelet, level=level, mode="symmetric")
        x_pad, pad_l, _ = _pad_for_swt(x, wavelet=wavelet, level=level)

        swt_coeffs = pywt.swt(x_pad, wavelet=wavelet, level=level, trim_approx=True, norm=True)
        pad_energy = float(np.sum(x_pad**2))
        swt_energy = float(sum(np.sum(c**2) for c in swt_coeffs))
        assert np.isclose(swt_energy, pad_energy, rtol=1e-9), "SWT energy conservation failed."

        mra_coeffs = pywt.mra(x_pad, wavelet=wavelet, level=level, transform="swt")
        mra_cropped = {
            name: arr[pad_l : pad_l + n] for name, arr in zip(scale_names, mra_coeffs)
        }
        recon = sum(mra_cropped.values())
        max_recon_err = float(np.max(np.abs(recon - x)))
        assert max_recon_err < 1e-10, f"MRA reconstruction error too large: {max_recon_err}"

        swt_interior = {
            name: arr[pad_l + l_max : pad_l + n - l_max]
            for name, arr in zip(scale_names, swt_coeffs)
        }
        total_int_energy = float(sum(np.sum(v**2) for v in swt_interior.values()))

        for idx, name in enumerate(scale_names):
            n_dwt = len(dwt_coeffs[idx])
            n_modwt_interior = int((~boundary_flag).sum())
            energy_pct = float(np.sum(swt_interior[name] ** 2) / total_int_energy * 100.0)
            comp_rows.append(
                {
                    "asset": col,
                    "scale": name,
                    "horizon_band": band_horizons[name],
                    "dwt_n_obs": n_dwt,
                    "dwt_tail_5pct_n": int(np.floor(n_dwt * TAIL_ALPHA)),
                    "modwt_interior_n": n_modwt_interior,
                    "modwt_tail_5pct_n": int(np.floor(n_modwt_interior * TAIL_ALPHA)),
                    "modwt_energy_pct": round(energy_pct, 2),
                }
            )

        df_col = pd.DataFrame(
            {
                "date": std_resid.index,
                "asset": col,
                "raw_z": x,
                "HF": mra_cropped["D1"] + mra_cropped["D2"],
                "MF": mra_cropped["D3"] + mra_cropped["D4"],
                "LF": mra_cropped[f"S{level}"],
                "D1": mra_cropped["D1"],
                "D2": mra_cropped["D2"],
                "D3": mra_cropped["D3"],
                "D4": mra_cropped["D4"],
                f"S{level}": mra_cropped[f"S{level}"],
                "boundary_flag": boundary_flag,
            }
        )
        band_frames.append(df_col)

    bands_df = pd.concat(band_frames, ignore_index=True)
    comp_df = pd.DataFrame(comp_rows)
    return bands_df, comp_df


def run_stage1(
    dataset: str,
    proc_dir: Path | str = "data/processed",
    art_dir: Path | str = "artifacts",
) -> None:
    """Run full Stage 1 pipeline for 'synthetic' or 'market' returns."""
    proc_path = Path(proc_dir)
    art_path = Path(art_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    ret_file = proc_path / f"{dataset}_returns.parquet"
    if not ret_file.exists():
        raise FileNotFoundError(f"Missing {ret_file}. Run src/data_{dataset}.py first.")

    returns = pd.read_parquet(ret_file)
    print(f"\n================ STAGE 1: {dataset.upper()} ================")
    print(f"Loaded returns: {returns.shape[0]} days x {returns.shape[1]} assets")

    std_resid, cond_vol, diag_df = filter_ar1_garch11(returns)
    bands_df, comp_df = decompose_wavelets(std_resid, wavelet=WAVELET, level=LEVEL)

    std_resid.to_parquet(proc_path / f"{dataset}_garch_resid.parquet")
    cond_vol.to_parquet(proc_path / f"{dataset}_garch_vol.parquet")
    bands_df.to_parquet(proc_path / f"{dataset}_wavelet_bands.parquet", index=False)

    diag_df.to_csv(art_path / f"stage1_{dataset}_garch_diagnostics.csv", index=False)
    comp_df.to_csv(art_path / f"stage1_{dataset}_wavelet_comparison.csv", index=False)

    print("\n--- AR(1)-GARCH(1,1)-t Diagnostics (Ljung-Box p on squared series) ---")
    print(diag_df.to_string(index=False))

    print("\n--- DWT vs MODWT/SWT Comparison (First Asset Sample) ---")
    first_asset = returns.columns[0]
    print(comp_df[comp_df["asset"] == first_asset].to_string(index=False))

    band_energy = comp_df.groupby("scale", sort=False)["modwt_energy_pct"].mean().round(2)
    print("\n--- Mean MODWT Variance Share (%) Across All 4 Assets ---")
    print(band_energy.to_string())


if __name__ == "__main__":
    for ds in ("synthetic", "market"):
        run_stage1(ds)

