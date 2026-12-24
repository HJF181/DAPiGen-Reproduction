#!/usr/bin/env python3
"""合并 TOP1_PPO 超算 Stage 4B v3 (900-800 K + 775-250 K) 并按基准标准拟合 Tg / CLTE。"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from analyze_md_simple import MAX_V_RATIO, fit_bilinear_tg  # noqa: E402

ORIG_DIR = ROOT / "hpc_results" / "TOP1_PPO" / "stage4b_orig_900_800"
DT05_DIR = ROOT / "hpc_results" / "TOP1_PPO" / "stage4b_dt05_775_250"
OUT_DIR = ROOT / "hpc_results" / "TOP1_PPO"
OUT_VT_CSV = OUT_DIR / "cooling_vt_data.csv"
OUT_PNG = ROOT / "reports" / "top1_ppo_cooling_vt.png"
ANCHOR_CSV = ROOT / "data" / "md_summary_simple.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_plateau(path: Path) -> dict[str, float | int | str]:
    m = re.search(r"T(\d+)K\.dat$", path.name)
    t_set = int(m.group(1))
    data = np.loadtxt(path, comments="#")
    t_k = data[:, 1]
    rho = data[:, 3]
    vsp = data[:, 4]
    return {
        "T_set_K": t_set,
        "source": path.parent.name,
        "n_frames": int(len(data)),
        "T_actual_K": float(np.mean(t_k)),
        "T_actual_C": float(np.mean(t_k) - 273.15),
        "Rho_Mean_g_cm3": float(np.mean(rho)),
        "Rho_SD_g_cm3": float(np.std(rho, ddof=1)),
        "SpecVol_Mean_cm3_g": float(np.mean(vsp)),
        "SpecVol_SD_cm3_g": float(np.std(vsp, ddof=1)),
    }


def main() -> None:
    files = sorted(ORIG_DIR.glob("sample_T*.dat")) + sorted(DT05_DIR.glob("sample_T*.dat"))
    rows = [load_plateau(p) for p in files]
    rows.sort(key=lambda r: int(r["T_set_K"]))

    # 检查温度平台完整且无重复
    t_sets = [int(r["T_set_K"]) for r in rows]
    expected = list(range(250, 901, 25))
    assert t_sets == expected, f"温度平台不完整或有重复: {t_sets}"

    # 保存合并后的降温表
    with OUT_VT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    t_set = np.array([int(r["T_set_K"]) for r in rows], dtype=int)
    t_c = np.array([float(r["T_actual_C"]) for r in rows], dtype=float)
    v = np.array([float(r["SpecVol_Mean_cm3_g"]) for r in rows], dtype=float)
    v_sd = np.array([float(r["SpecVol_SD_cm3_g"]) for r in rows], dtype=float)
    rho = np.array([float(r["Rho_Mean_g_cm3"]) for r in rows], dtype=float)

    idx_300 = int(np.where(t_set == 300)[0][0])
    v_300 = float(v[idx_300])
    rho_300 = float(rho[idx_300])
    v_ratio = v / v_300

    # 与 analyze_md_simple.py 完全相同的尾点截断规则
    trimmed = np.zeros(len(t_c), dtype=bool)
    for i in range(len(t_c) - 1, -1, -1):
        if v_ratio[i] > MAX_V_RATIO and int((~trimmed).sum()) > 15:
            trimmed[i] = True
        else:
            break

    keep = ~trimmed
    fit = fit_bilinear_tg(t_c[keep], v[keep], v_sd[keep])
    clte_md = (float(fit["slope_glass"]) / v_300) / 3.0 * 1e6
    tg_c = float(fit["tg_C"])

    print(f"TOP1_PPO (27 plateaus, {t_sets[0]}–{t_sets[-1]} K, trimmed {int(trimmed.sum())} high-T points)")
    print(f"  MD Tg (C)         = {tg_c:.1f}  ({tg_c + 273.15:.1f} K)")
    print(f"  MD CLTE (ppm/K)   = {clte_md:.1f}")
    print(f"  rho_300K (g/cm^3) = {rho_300:.3f} (SD {rows[idx_300]['Rho_SD_g_cm3']:.4f})")
    print(f"  V_300K (cm^3/g)   = {v_300:.4f}")
    if trimmed.any():
        print(f"  trimmed T_set (K) = {[int(x) for x in t_set[trimmed]]}")

    print("\n--- 与 4 个基准分子对比 (md_summary_simple.csv) ---")
    print(f"{'ID':<9} | {'名称':<22} | {'MD Tg (C)':>9} | {'MD CLTE':>8} | {'rho_300K':>8}")
    print("-" * 68)
    with ANCHOR_CSV.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            print(
                f"{r['anchor_id']:<9} | {r['short_name']:<22} | "
                f"{float(r['md_tg_C']):>9.1f} | {float(r['md_clte_ppm']):>8.1f} | {float(r['rho_300K_g_cm3']):>8.3f}"
            )
    print(f"{'TOP1_PPO':<9} | {'PPO Top-1 (Ep.2)':<22} | {tg_c:>9.1f} | {clte_md:>8.1f} | {rho_300:>8.3f}")

    # 画清爽 V(T) 降温曲线图
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=160)
    t_keep, v_keep, sd_keep = t_c[keep], v[keep], v_sd[keep]
    ax.errorbar(
        t_keep, v_keep, yerr=sd_keep, fmt="o", ms=5,
        color="#2b6cb0", ecolor="#a0c4e8", elinewidth=1.2, capsize=2,
        label="MD cooling data (900-250 K)",
    )
    if trimmed.any():
        ax.scatter(t_c[trimmed], v[trimmed], marker="x", s=55, lw=2, color="#888888", label="Trimmed high-T tail")

    t_g_line = np.linspace(t_keep.min(), tg_c, 40)
    t_r_line = np.linspace(tg_c, t_keep.max(), 40)
    ax.plot(t_g_line, fit["v0"] + fit["slope_glass"] * (t_g_line - tg_c), "-", lw=2.3, color="#1a365d",
            label=f"Glass line (CLTE = {clte_md:.1f} ppm/K)")
    ax.plot(t_r_line, fit["v0"] + fit["slope_rubber"] * (t_r_line - tg_c), "-", lw=2.3, color="#c53030",
            label="Rubber line")
    ax.axvline(tg_c, color="#c53030", ls="--", lw=1.4, label=f"MD Tg = {tg_c:.1f} C")

    card = (
        f"rho (300 K) = {rho_300:.3f} g/cm^3\n"
        f"MD Tg = {tg_c:.1f} C ({tg_c + 273.15:.1f} K)\n"
        f"MD CLTE = {clte_md:.1f} ppm/K"
    )
    ax.text(
        0.03, 0.96, card, transform=ax.transAxes, va="top", ha="left",
        fontsize=9, bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7fafc", edgecolor="#cbd5e0"),
    )
    ax.set_title("TOP1_PPO  |  Stage 4B v3 Cooling Curve (HPC Job 19419)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Temperature (C)", fontsize=10)
    ax.set_ylabel("Specific Volume  V = 1/rho  (cm^3/g)", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)

    print(f"\n[SHA256]")
    for p in [OUT_VT_CSV, OUT_PNG, DT05_DIR / "cooled_250K.data", DT05_DIR / "log.stage4b_cooling_pcff_dt05"]:
        print(f"  {p.name:<34} {sha256_file(p)}")


if __name__ == "__main__":
    main()
