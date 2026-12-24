#!/usr/bin/env python3
"""Generate minimalist 4-anchor (10xDP=20, PCFF+AM1-BCC) summary plots & stats."""
from __future__ import annotations

import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("DP20_ROOT", r"e:\paper_reading\PI_ClosedLoop\md_runs_dp20_bcc")
OUT_DIR = os.environ.get("DP20_OUT", r"e:\paper_reading\PI_ClosedLoop\reports")
os.makedirs(OUT_DIR, exist_ok=True)

ANCHORS = [
    ("ANC_01", "PMDA+4,4-ODA (Kapton)", 391.5, 42.0),
    ("ANC_02", "PMDA+p-TPDA", 405.0, -0.73),
    ("ANC_06", "s-BPDA+TFMB", 359.0, 18.0),
    ("ANC_12", "i-BPDA+TFMB", 382.0, 68.0),
]

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_bilinear(T_C: np.ndarray, V: np.ndarray, Tg_C: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low = T_C <= Tg_C
    high = T_C >= Tg_C
    X_lo = np.vstack([np.ones(low.sum()), T_C[low] - Tg_C]).T
    X_hi = np.vstack([np.ones(high.sum()), T_C[high] - Tg_C]).T
    # Continuous piecewise linear fit fixed at Tg_C
    x_shift = T_C - Tg_C
    A = np.column_stack([np.ones_like(x_shift), np.minimum(x_shift, 0.0), np.maximum(x_shift, 0.0)])
    coef, *_ = np.linalg.lstsq(A, V, rcond=None)
    t_lo = np.linspace(T_C.min(), Tg_C, 50)
    t_hi = np.linspace(Tg_C, T_C.max(), 50)
    v_lo = coef[0] + coef[1] * (t_lo - Tg_C)
    v_hi = coef[0] + coef[2] * (t_hi - Tg_C)
    return t_lo, v_lo, v_hi


def main() -> None:
    rows = []
    fig_vt, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=160)
    axes = axes.ravel()

    for ax, (aid, name, exp_tg, exp_clte) in zip(axes, ANCHORS):
        s4a_p = os.path.join(ROOT, aid, "stage4a_features.json")
        if not os.path.exists(s4a_p):
            s4a_p = os.path.join(ROOT, aid, "stage4a_equil", "stage4a_features.json")
        s4b_p = os.path.join(ROOT, aid, "stage4b_result.json")
        if not os.path.exists(s4b_p):
            s4b_p = os.path.join(ROOT, aid, "stage4b_cooling_v3", "stage4b_result.json")
        vt_p = os.path.join(ROOT, aid, "cooling_vt_data.csv")
        if not os.path.exists(vt_p):
            vt_p = os.path.join(ROOT, aid, "stage4b_cooling_v3", "cooling_vt_data.csv")
        s4a = json.load(open(s4a_p, encoding="utf-8"))
        s4b = json.load(open(s4b_p, encoding="utf-8"))
        df = pd.read_csv(vt_p)

        t_c = df["T_actual_C"].to_numpy()
        v = df["SpecVol_Mean_cm3_g"].to_numpy()
        v_sd = df["SpecVol_SD_cm3_g"].to_numpy()
        trimmed_K = set(s4b.get("superheat_trimmed_plateaus_K", []))
        is_trim = df["T_set_K"].isin(trimmed_K).to_numpy()

        md_tg = float(s4b["md_tg_C"])
        md_tg_sd = float(s4b.get("md_tg_boot_sd_C", s4b.get("md_tg_se_C", np.nan)))

        # Plot kept and trimmed points
        ax.errorbar(
            t_c[~is_trim], v[~is_trim], yerr=v_sd[~is_trim],
            fmt="o", color="#1f77b4", markersize=4.5, elinewidth=0.9, capsize=2, label="Fitted points"
        )
        if is_trim.any():
            ax.scatter(
                t_c[is_trim], v[is_trim], facecolors="none", edgecolors="#999999",
                s=36, linewidths=1.3, zorder=4, label=f"Trimmed (>1.12, n={is_trim.sum()})"
            )

        # Piecewise fit curve
        t_lo, v_lo, v_hi = fit_bilinear(t_c[~is_trim], v[~is_trim], md_tg)
        t_hi = np.linspace(md_tg, t_c[~is_trim].max(), 50)
        ax.plot(t_lo, v_lo, color="#d62728", linewidth=1.8)
        ax.plot(t_hi, v_hi, color="#d62728", linewidth=1.8, label=f"Bilinear R²={s4b['bilinear_r2']:.4f}")

        ax.axvline(md_tg, color="#d62728", linestyle="--", linewidth=1.2, label=f"MD Tg = {md_tg:.1f} ± {md_tg_sd:.1f} °C")
        ax.axvline(exp_tg, color="#2ca02c", linestyle=":", linewidth=1.4, label=f"Exp Tg = {exp_tg:.1f} °C")

        ax.set_title(f"{aid}: {name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Specific Volume (cm³/g)")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.5, loc="upper left", frameon=True)

        rows.append({
            "anchor_id": aid,
            "name": name,
            "rho_300K": s4a["rho_300K_g_cm3"],
            "rho_cooled_300K": s4b["rho_cooled_300K_g_cm3"],
            "ffv_bondi": s4a["ffv_bondi"],
            "ced_J_cm3": s4a["ced_J_cm3"],
            "rg_A": s4a["rg_300K_mean_A"],
            "R_3D_rod": s4a["R_3D_rod"],
            "R_3D_rod_sd": s4a["R_3D_rod_sd"],
            "dihedral_sd_deg": s4a["dihedral_fluct_sd_deg"],
            "exp_tg_C": exp_tg,
            "md_tg_C": md_tg,
            "md_tg_sd_C": md_tg_sd,
            "tg_diff_C": md_tg - exp_tg,
            "exp_clte_ppm": exp_clte,
            "md_clte_iso_ppm": s4b["clte_md_iso_bilinear_ppm"],
            "max_swing_C": s4b["max_endpoint_swing_C"],
            "bilinear_r2": s4b["bilinear_r2"],
        })

    fig_vt.suptitle("4 Anchors V(T) Cooling Curves (10×DP=20, PCFF + AM1-BCC)", fontsize=13, fontweight="bold")
    fig_vt.tight_layout(rect=[0, 0, 1, 0.96])
    vt_path = os.path.join(OUT_DIR, "dp20_bcc_4anchors_vt.png")
    fig_vt.savefig(vt_path)
    plt.close(fig_vt)

    sdf = pd.DataFrame(rows)
    csv_out = os.path.join(OUT_DIR, "dp20_bcc_4anchors_verified.csv")
    sdf.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # 2-panel physics check: Rg/sqrt(Lc) vs exp CLTE & MD Tg vs exp Tg
    x = sdf["R_3D_rod"].to_numpy()
    y = sdf["exp_clte_ppm"].to_numpy()
    lr = stats.linregress(x, y)
    rho_sp, p_sp = stats.spearmanr(x, y)

    fig_p, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=160)

    # Panel 1: Rg/sqrt(Lc) vs Exp CLTE
    ax1.errorbar(
        x, y, xerr=sdf["R_3D_rod_sd"].to_numpy(),
        fmt="o", color="#1f77b4", markersize=7.5, elinewidth=1.1, capsize=3, zorder=5
    )
    xx = np.linspace(x.min() - 0.08, x.max() + 0.08, 50)
    ax1.plot(xx, lr.slope * xx + lr.intercept, "--", color="#d62728", linewidth=1.6,
             label=f"Linear fit: y = {lr.slope:.1f}x + {lr.intercept:.1f}\nR² = {lr.rvalue**2:.4f}, r = {lr.rvalue:.4f}\nSpearman ρ = {rho_sp:.3f}")
    offsets = {"ANC_12": (8, 8), "ANC_01": (-52, 10), "ANC_06": (8, 8), "ANC_02": (-56, 10)}
    for _, r in sdf.iterrows():
        dx, dy = offsets.get(r["anchor_id"], (6, 6))
        ax1.annotate(r["anchor_id"], (r["R_3D_rod"], r["exp_clte_ppm"]),
                     xytext=(dx, dy), textcoords="offset points", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Chain Rigidity R_3D_rod = Rg / √Lc (Å^0.5)")
    ax1.set_ylabel("Experimental In-Plane CLTE (ppm/K)")
    ax1.set_title("A. Rg/√Lc vs Exp CLTE (4/4 Monotonic)", fontsize=11, fontweight="bold")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel 2: MD Tg vs Exp Tg
    exp_t = sdf["exp_tg_C"].to_numpy()
    md_t = sdf["md_tg_C"].to_numpy()
    md_sd = sdf["md_tg_sd_C"].to_numpy()
    mean_offset = float(np.mean(exp_t - md_t))
    mae_raw = float(np.mean(np.abs(exp_t - md_t)))
    mae_shifted = float(np.mean(np.abs(exp_t - (md_t + mean_offset))))

    ax2.errorbar(exp_t, md_t, yerr=md_sd, fmt="o", color="#1f77b4", markersize=7.5, elinewidth=1.1, capsize=3, zorder=5, label="Raw MD Tg (± boot SD)")
    ax2.plot([260, 430], [260, 430], "k:", linewidth=1.2, label="1:1 line")
    ax2.plot([260, 430], [260 - mean_offset, 430 - mean_offset], "--", color="#2ca02c", linewidth=1.3,
             label=f"Mean offset Δ = {mean_offset:+.1f} °C\n(Raw MAE={mae_raw:.1f} → Shifted={mae_shifted:.1f} °C)")
    tg_offsets = {"ANC_01": (8, -6), "ANC_02": (-56, -4), "ANC_06": (8, -4), "ANC_12": (8, -4)}
    for _, r in sdf.iterrows():
        dx, dy = tg_offsets.get(r["anchor_id"], (6, 6))
        ax2.annotate(r["anchor_id"], (r["exp_tg_C"], r["md_tg_C"]),
                     xytext=(dx, dy), textcoords="offset points", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(345, 420)
    ax2.set_ylim(260, 435)
    ax2.set_xlabel("Experimental Tg (°C)")
    ax2.set_ylabel("MD Tg (°C)")
    ax2.set_title("B. MD Tg vs Exp Tg (10×DP=20, PCFF+AM1-BCC)", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig_p.tight_layout()
    phys_path = os.path.join(OUT_DIR, "dp20_bcc_4anchors_rg_clte_tg.png")
    fig_p.savefig(phys_path)
    plt.close(fig_p)

    # Print summary stats
    print("=== LINEAR FIT: exp_CLTE = a * (Rg/sqrt(Lc)) + b ===")
    print(f"slope={lr.slope:.3f}, intercept={lr.intercept:.3f}, r={lr.rvalue:.4f}, R2={lr.rvalue**2:.4f}, p={lr.pvalue:.5f}")
    print(f"Spearman rho={rho_sp:.4f}, p={p_sp:.5f}")
    print("=== TG STATS ===")
    print(f"mean_offset (exp - MD) = {mean_offset:+.2f} C | raw MAE = {mae_raw:.2f} C | shifted MAE = {mae_shifted:.2f} C")
    print(f"MD Tg vs exp Tg Pearson r = {stats.pearsonr(exp_t, md_t)[0]:.4f}")
    print("=== OUTPUTS & SHA256 ===")
    for p in [vt_path, phys_path, csv_out]:
        print(f"{p}: {sha256_file(p)}")


if __name__ == "__main__":
    main()
