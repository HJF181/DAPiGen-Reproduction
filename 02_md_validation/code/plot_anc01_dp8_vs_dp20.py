#!/usr/bin/env python3
"""Compare ANC_01 (12 chains x DP=8) vs ANC_01_DP20 (10 chains x DP=20).

Generates a clean 2-panel comparison figure and prints piecewise thermal
expansion slopes and per-repeat-unit energetic comparisons.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_DIR = os.path.join(ROOT, "md_runs")
OUT_PNG = os.path.join(ROOT, "reports", "anc01_dp8_vs_dp20_vt.png")
EXP_TG_C = 391.5
EXP_CLTE_PPM = 42.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vt(mol_id: str) -> dict:
    vt_path = os.path.join(MD_DIR, mol_id, "cooling_vt_data.csv")
    res_path = os.path.join(MD_DIR, mol_id, "stage4b_result.json")
    s4a_path = os.path.join(MD_DIR, mol_id, "stage4a_features.json")
    with open(vt_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with open(res_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(s4a_path, "r", encoding="utf-8") as f:
        s4a = json.load(f)

    t_set = np.array([int(float(r["T_set_K"])) for r in rows], dtype=int)
    t_c = np.array([float(r["T_actual_C"]) for r in rows], dtype=float)
    t_k = np.array([float(r["T_actual_K"]) for r in rows], dtype=float)
    v = np.array([float(r["SpecVol_Mean_cm3_g"]) for r in rows], dtype=float)
    v_sd = np.array([float(r["SpecVol_SD_cm3_g"]) for r in rows], dtype=float)
    v_ratio = np.array([float(r["V_Ratio_300K"]) for r in rows], dtype=float)
    pe = np.array([float(r["PE_Mean_kcal_mol"]) for r in rows], dtype=float)
    evdw = np.array([float(r["Evdw_Mean_kcal_mol"]) for r in rows], dtype=float)
    epair = np.array([float(r["Epair_Mean_kcal_mol"]) for r in rows], dtype=float)
    trimmed = np.array([str(r.get("Superheat_Trimmed", "")).strip().lower() == "true" for r in rows], dtype=bool)
    order = np.argsort(t_k)
    return {
        "mol_id": mol_id,
        "T_set_K": t_set[order],
        "T_K": t_k[order],
        "T_C": t_c[order],
        "V": v[order],
        "V_sd": v_sd[order],
        "V_ratio": v_ratio[order],
        "PE": pe[order],
        "Evdw": evdw[order],
        "Epair": epair[order],
        "trimmed": trimmed[order],
        "res": res,
        "s4a": s4a,
        "vt_path": vt_path,
        "res_path": res_path,
        "s4a_path": s4a_path,
    }


def fit_bilinear_fixed_tg(t_c: np.ndarray, v: np.ndarray, tg_c: float) -> tuple[np.ndarray, float, float]:
    """Fit continuous bilinear curve v(T) = v0 + m_g*(T-tg) + (m_r-m_g)*max(0, T-tg)."""
    x1 = t_c - tg_c
    x2 = np.maximum(0.0, t_c - tg_c)
    X = np.column_stack([np.ones_like(t_c), x1, x2])
    beta, _, _, _ = np.linalg.lstsq(X, v, rcond=None)
    v0, m_g, dm = beta
    m_r = m_g + dm
    pred = v0 + m_g * x1 + dm * x2
    return pred, float(m_g), float(m_r)


def fit_trilinear_curve(t_c: np.ndarray, v: np.ndarray, t1_c: float, t2_c: float) -> np.ndarray:
    x1 = t_c - t1_c
    x2 = np.maximum(0.0, t_c - t1_c)
    x3 = np.maximum(0.0, t_c - t2_c)
    X = np.column_stack([np.ones_like(t_c), x1, x2, x3])
    beta, _, _, _ = np.linalg.lstsq(X, v, rcond=None)
    return X @ beta


def window_alpha_v(d: dict, t_lo_k: int, t_hi_k: int) -> float:
    mask = (d["T_set_K"] >= t_lo_k) & (d["T_set_K"] <= t_hi_k)
    idx_300 = np.where(d["T_set_K"] == 300)[0][0]
    v_300 = d["V"][idx_300]
    slope = np.polyfit(d["T_K"][mask], d["V"][mask], 1)[0]
    return float(slope / v_300 * 1e4)  # 1e-4 / K


def main() -> None:
    d8 = load_vt("ANC_01")
    d20 = load_vt("ANC_01_DP20")

    print("=== Topology & Per-Repeat-Unit Check ===")
    for label, d, n_units in [
        ("ANC_01 (12x DP=8)", d8, 12 * 8),
        ("ANC_01_DP20 (10x DP=20)", d20, 10 * 20),
    ]:
        s4a, res = d["s4a"], d["res"]
        idx_300 = np.where(d["T_set_K"] == 300)[0][0]
        print(
            f"{label}: n_units={n_units}, "
            f"rho_300_s4a={s4a['rho_300K_g_cm3']:.4f}, "
            f"rho_300_cool={res['rho_cooled_300K_g_cm3']:.4f}, "
            f"V_300={d['V'][idx_300]:.5f} cm3/g, "
            f"PE/unit={d['PE'][idx_300]/n_units:.2f} kcal/mol, "
            f"Epair/unit={d['Epair'][idx_300]/n_units:.2f} kcal/mol, "
            f"Evdw/unit={d['Evdw'][idx_300]/n_units:.2f} kcal/mol, "
            f"FFV={s4a['ffv_bondi']:.4f}, CED={s4a['ced_J_cm3']:.2f} J/cm3"
        )

    print("\n=== Piecewise Volumetric Thermal Expansion alpha_V (1e-4 / K) ===")
    windows = [
        ("250-475 K (-23 to 202 C, glass)", 250, 475),
        ("500-600 K (227 to 327 C, pre-Tg)", 500, 600),
        ("625-750 K (352 to 477 C, mid-rubber)", 625, 750),
        ("775-850 K (502 to 577 C, hi-rubber)", 775, 850),
        ("825-900 K (552 to 627 C, tail)", 825, 900),
        ("650-850 K (377 to 577 C, all rubber)", 650, 850),
    ]
    for name, lo, hi in windows:
        a8 = window_alpha_v(d8, lo, hi)
        a20 = window_alpha_v(d20, lo, hi)
        print(f"  {name:38s}: DP=8 {a8:6.3f} | DP=20 {a20:6.3f} | diff {a20 - a8:+6.3f}")

    # Plot 2-panel comparison
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=160)

    specs = [
        ("ANC_01 (12×DP=8, 3768 atoms)", d8, "#2b6cb0", "o"),
        ("ANC_01_DP20 (10×DP=20, 7820 atoms)", d20, "#d95f02", "s"),
    ]

    # Panel 1: Specific volume V(T) + v3 bilinear fit
    for label, d, color, marker in specs:
        keep = ~d["trimmed"]
        trim = d["trimmed"]
        tg_c = float(d["res"]["md_tg_C"])
        t_grid = np.linspace(d["T_C"][keep].min(), d["T_C"][keep].max(), 200)
        # Fit slope using the kept range with reported v3 Tg
        _, m_g, m_r = fit_bilinear_fixed_tg(d["T_C"][keep], d["V"][keep], tg_c)
        # Compute intercept at tg_c
        x1 = d["T_C"][keep] - tg_c
        x2 = np.maximum(0.0, d["T_C"][keep] - tg_c)
        v0 = float(np.mean(d["V"][keep] - m_g * x1 - (m_r - m_g) * x2))
        y_grid = v0 + m_g * (t_grid - tg_c) + (m_r - m_g) * np.maximum(0.0, t_grid - tg_c)

        ax1.errorbar(
            d["T_C"][keep], d["V"][keep], yerr=d["V_sd"][keep],
            fmt=marker, color=color, ms=4.5, lw=0.9, elinewidth=0.8, alpha=0.88,
            capsize=1.8, label=f"{label}  (Tg={tg_c:.1f} °C, CLTE={d['res']['clte_md_iso_bilinear_ppm']:.1f})"
        )
        if trim.any():
            ax1.scatter(
                d["T_C"][trim], d["V"][trim],
                facecolors="none", edgecolors=color, marker=marker, s=46, lw=1.4, zorder=4
            )
        ax1.plot(t_grid, y_grid, color=color, lw=1.8, alpha=0.95)
        ax1.axvline(tg_c, color=color, ls="--", lw=1.1, alpha=0.65)

    # Trilinear curve overlay for DP=20 (dashed faint) to visualize the 3-slope bend
    tri20 = d20["res"]["trilinear_audit"]
    if tri20.get("available"):
        y_tri = fit_trilinear_curve(d20["T_C"], d20["V"], tri20["t1_tg_C"], tri20["t2_superheat_C"])
        ax1.plot(
            d20["T_C"], y_tri, color="#d95f02", ls=":", lw=1.5, alpha=0.8,
            label=f"DP=20 3-seg audit (T1={tri20['t1_tg_C']:.0f} °C, T2={tri20['t2_superheat_C']:.0f} °C)"
        )

    ax1.axvline(EXP_TG_C, color="#222222", ls="-.", lw=1.3, alpha=0.8, label=f"Exp Tg = {EXP_TG_C:.1f} °C")
    ax1.set_title("A. Specific Volume v(T) & Bilinear v3 Fit", fontweight="bold", pad=10)
    ax1.set_xlabel("Temperature (°C)")
    ax1.set_ylabel("Specific Volume (cm³/g)")
    ax1.grid(True, ls=":", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel 2: Relative expansion V(T)/V(300K) + superheat guard line
    for label, d, color, marker in specs:
        keep = ~d["trimmed"]
        trim = d["trimmed"]
        short_lbl = "DP=8" if "DP20" not in d["mol_id"] else "DP=20"
        ax2.plot(
            d["T_C"][keep], d["V_ratio"][keep],
            color=color, marker=marker, ms=4.5, lw=1.4, alpha=0.9,
            label=f"{short_lbl} kept (n={keep.sum()})"
        )
        if trim.any():
            ax2.scatter(
                d["T_C"][trim], d["V_ratio"][trim],
                facecolors="none", edgecolors=color, marker=marker, s=52, lw=1.5, zorder=4,
                label=f"{short_lbl} trimmed (>1.12)"
            )

    # Highlight the 300-575 C divergence visually via subtle text annotation
    ax2.axhline(1.12, color="#c53030", ls="--", lw=1.2, alpha=0.8, label="v3 guard: V/V(300K) = 1.12")
    ax2.axvline(EXP_TG_C, color="#222222", ls="-.", lw=1.3, alpha=0.75)
    ax2.annotate(
        "DP=20 expands less\nin 300–575 °C,\nthen jumps at 602 °C",
        xy=(576, 1.1037), xytext=(330, 1.108),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.0),
        fontsize=8.2, color="#9c4221",
    )
    ax2.set_title("B. Normalized Expansion V(T)/V(300 K) & Superheat Tail", fontweight="bold", pad=10)
    ax2.set_xlabel("Temperature (°C)")
    ax2.set_ylabel("V(T) / V(300 K)")
    ax2.grid(True, ls=":", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("ANC_01 (Kapton: PMDA + 4,4-ODA) — Chain-Length Test: DP=8 vs DP=20", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)

    print(f"\nSaved figure: {OUT_PNG}")
    print("\n=== SHA256 Audit ===")
    for p in [d8["vt_path"], d8["res_path"], d20["vt_path"], d20["res_path"], OUT_PNG]:
        print(f"  {sha256_file(p)}  {p}")


if __name__ == "__main__":
    main()
