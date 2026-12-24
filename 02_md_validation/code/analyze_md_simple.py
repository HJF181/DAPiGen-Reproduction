#!/usr/bin/env python3
"""聚酰亚胺 (PI) 分子动力学极简分析与作图脚本。

功能（只做最核心、最直观的 4 个物理量，零复杂黑话）：
  1. 读取每个分子的室温平衡数据 (stage4a_features.json)：密度 rho、回转半径 Rg、链直度 Rg/sqrt(Lc)
  2. 读取降温曲线 (cooling_vt_data.csv)：温度 T 与比容 V = 1/rho
  3. 去掉最上面过度膨胀的高温尾点 (V/V_300K > 1.12)，用经典的“两段连续直线”拟合：
     - 两直线交点 = 模拟玻璃化转变温度 MD-Tg (°C)
     - 低温玻璃态直线斜率 -> 线性热膨胀系数 MD-CLTE (ppm/K)
  4. 自动输出：
     - 极简结果总表：data/md_summary_simple.csv（仅 9 列）
     - 清爽降温曲线图：reports/md_4anchors_simple_summary.png

运行方式（在 PI_ClosedLoop 目录下）：
  python code/analyze_md_simple.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 路径设置（自动定位到 PI_ClosedLoop 根目录）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANCHORS_CSV = os.path.join(ROOT, "data", "phase1_anchors_12.csv")
MD_DIR = os.path.join(ROOT, "md_runs")
OUT_CSV = os.path.join(ROOT, "data", "md_summary_simple.csv")
OUT_PNG = os.path.join(ROOT, "reports", "md_4anchors_simple_summary.png")

# 高温过度膨胀截断阈值：比容超过 300 K 的 1.12 倍时，视为高温过热尾点不参与直线拟合
MAX_V_RATIO = 1.12


def load_anchors_info(csv_path: str) -> dict[str, dict[str, str]]:
    """读取分子名称与实验参考值 (Exp Tg, Exp CLTE)。"""
    info = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            info[row["anchor_id"]] = row
    return info


def load_cooling_csv(csv_path: str) -> dict[str, np.ndarray]:
    """读取降温过程的温度 T (°C)、比容 V (cm^3/g) 及其标准差。"""
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    t_set = np.array([int(float(r["T_set_K"])) for r in rows], dtype=int)
    t_c = np.array([float(r["T_actual_C"]) for r in rows], dtype=float)
    v = np.array([float(r["SpecVol_Mean_cm3_g"]) for r in rows], dtype=float)
    v_sd = np.array([float(r["SpecVol_SD_cm3_g"]) for r in rows], dtype=float)
    order = np.argsort(t_c)
    t_set, t_c, v, v_sd = t_set[order], t_c[order], v[order], v_sd[order]

    # 以 300 K 比容为基准，计算相对膨胀比 V(T) / V(300 K)
    idx_300 = np.where(t_set == 300)[0]
    v_300 = float(v[idx_300[0]]) if len(idx_300) else float(v[0])
    v_ratio = v / v_300

    # 从最高温端连续裁掉过度膨胀 (V/V_300K > 1.12) 的尾部点
    trimmed = np.zeros(len(t_c), dtype=bool)
    for i in range(len(t_c) - 1, -1, -1):
        if v_ratio[i] > MAX_V_RATIO and int((~trimmed).sum()) > 15:
            trimmed[i] = True
        else:
            break

    return {
        "T_set_K": t_set,
        "T_C": t_c,
        "V": v,
        "V_sd": v_sd,
        "V_300K": v_300,
        "trimmed": trimmed,
    }


def fit_bilinear_tg(t_c: np.ndarray, v: np.ndarray, v_sd: np.ndarray) -> dict[str, float | np.ndarray]:
    """经典两段连续直线拟合：
       T <= Tg:  V(T) = v0 + m_glass  * (T - Tg)
       T >  Tg:  V(T) = v0 + m_rubber * (T - Tg)
    """
    # 使用 1/sigma_V 权重：波动小的低温点权重略高，波动大的高温点权重略低
    w = 1.0 / np.maximum(v_sd, 1e-5)
    sw = np.sqrt(w)

    # 在两端各至少保留 5 个点的范围内，网格搜索最优拐点 Tg
    tg_grid = np.linspace(t_c[5], t_c[-6], 500)
    best = None
    for tg in tg_grid:
        x_glass = np.minimum(t_c - tg, 0.0)
        x_rubber = np.maximum(t_c - tg, 0.0)
        X = np.column_stack([np.ones_like(t_c), x_glass, x_rubber])
        beta, _, _, _ = np.linalg.lstsq(X * sw[:, None], v * sw, rcond=None)
        v0, m_g, m_r = float(beta[0]), float(beta[1]), float(beta[2])
        # 物理约束：高温橡胶态斜率必须大于低温玻璃态斜率，且均为正值
        if m_g <= 0.0 or m_r <= m_g:
            continue
        pred = X @ beta
        wsse = float(np.sum(w * (v - pred) ** 2))
        if best is None or wsse < best["wsse"]:
            best = {
                "tg_C": float(tg),
                "v0": v0,
                "slope_glass": m_g,
                "slope_rubber": m_r,
                "wsse": wsse,
                "pred": pred,
            }
    if best is None:
        raise RuntimeError("两段直线拟合失败，请检查降温曲线数据。")
    return best


def main() -> None:
    anchors_info = load_anchors_info(ANCHORS_CSV)

    # 自动扫描 md_runs 下所有包含 cooling_vt_data.csv 的分子目录
    mol_ids = sorted(
        d for d in os.listdir(MD_DIR)
        if os.path.isdir(os.path.join(MD_DIR, d))
        and os.path.exists(os.path.join(MD_DIR, d, "cooling_vt_data.csv"))
    )
    if not mol_ids:
        print("未在 md_runs/ 中找到已完成的分子数据。")
        return

    summary_rows = []
    plot_items = []

    print("=" * 98)
    print(f"{'ID':<7} | {'分子名称':<22} | {'密度':>5} | {'Exp/MD Tg (°C)':>16} | {'Exp/MD CLTE':>14} | {'链直度':>6} | {'Rg(Å)':>5}")
    print("-" * 98)

    for aid in mol_ids:
        mdir = os.path.join(MD_DIR, aid)
        s4a = json.load(open(os.path.join(mdir, "stage4a_features.json"), encoding="utf-8"))
        vt = load_cooling_csv(os.path.join(mdir, "cooling_vt_data.csv"))

        keep = ~vt["trimmed"]
        fit = fit_bilinear_tg(vt["T_C"][keep], vt["V"][keep], vt["V_sd"][keep])

        # 线性热膨胀系数公式：CLTE = (1/3) * (1/V_300K) * (dV/dT)_glass * 1e6 (ppm/K)
        clte_md = (fit["slope_glass"] / vt["V_300K"]) / 3.0 * 1e6

        meta = anchors_info.get(aid, {})
        short_name = meta.get("short_name", aid)
        exp_tg = float(meta["exp_tg_c"]) if meta.get("exp_tg_c") else float("nan")
        exp_clte = float(meta["exp_clte_ppm"]) if meta.get("exp_clte_ppm") else float("nan")

        rho = float(s4a["rho_300K_g_cm3"])
        rg = float(s4a["rg_300K_mean_A"])
        straightness = float(s4a["R_3D_rod"])  # Rg / sqrt(Lc)，越大越像直棒

        row = {
            "anchor_id": aid,
            "short_name": short_name,
            "exp_tg_C": round(exp_tg, 1),
            "md_tg_C": round(fit["tg_C"], 1),
            "exp_clte_ppm": round(exp_clte, 2),
            "md_clte_ppm": round(clte_md, 1),
            "rho_300K_g_cm3": round(rho, 3),
            "rg_300K_A": round(rg, 2),
            "chain_straightness": round(straightness, 3),
        }
        summary_rows.append(row)
        plot_items.append((row, vt, fit))

        print(
            f"{aid:<7} | {short_name:<22} | {rho:5.2f} | "
            f"{exp_tg:6.1f} / {fit['tg_C']:6.1f}  | {exp_clte:5.1f} / {clte_md:5.1f}  | "
            f"{straightness:6.2f} | {rg:5.1f}"
        )

    print("=" * 98)

    # 1. 保存极简总表（仅 9 列，Excel 可直接打开）
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n[已保存极简结果表] {OUT_CSV}")

    # 2. 绘制清爽 V(T) 降温曲线总览图
    n = len(plot_items)
    ncols = 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.2, 4.8 * nrows), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (row, vt, fit) in zip(axes_flat, plot_items):
        keep = ~vt["trimmed"]
        t_keep, v_keep, sd_keep = vt["T_C"][keep], vt["V"][keep], vt["V_sd"][keep]
        t_trim, v_trim = vt["T_C"][~keep], vt["V"][~keep]
        tg = fit["tg_C"]

        # 原始散点
        ax.errorbar(
            t_keep, v_keep, yerr=sd_keep, fmt="o", ms=5,
            color="#2b6cb0", ecolor="#a0c4e8", elinewidth=1.2, capsize=2,
            label="MD cooling data",
        )
        if len(t_trim) > 0:
            ax.scatter(t_trim, v_trim, marker="x", s=55, linewidths=2, color="#888888", label="Trimmed high-T tail")

        # 低温玻璃态直线 + 高温橡胶态直线
        t_g_line = np.linspace(t_keep.min(), tg, 40)
        t_r_line = np.linspace(tg, t_keep.max(), 40)
        v_g_line = fit["v0"] + fit["slope_glass"] * (t_g_line - tg)
        v_r_line = fit["v0"] + fit["slope_rubber"] * (t_r_line - tg)
        ax.plot(t_g_line, v_g_line, "-", lw=2.3, color="#1a365d", label=f"Glass line (CLTE = {row['md_clte_ppm']:.1f})")
        ax.plot(t_r_line, v_r_line, "-", lw=2.3, color="#c53030", label="Rubber line")

        # 拐点 Tg 竖线 & 实验 Tg 参考线
        ax.axvline(tg, color="#c53030", ls="--", lw=1.4, label=f"MD Tg = {tg:.1f} C")
        if not math.isnan(row["exp_tg_C"]):
            ax.axvline(row["exp_tg_C"], color="#dd6b20", ls=":", lw=1.5, label=f"Exp Tg = {row['exp_tg_C']:.1f} C")

        # 左上角清爽信息卡（只放最核心 3 行）
        card = (
            f"rho (300 K) = {row['rho_300K_g_cm3']:.2f} g/cm^3\n"
            f"Chain straightness = {row['chain_straightness']:.2f} (Rg={row['rg_300K_A']:.1f} A)\n"
            f"Exp CLTE = {row['exp_clte_ppm']:.1f} | MD CLTE = {row['md_clte_ppm']:.1f} ppm/K"
        )
        ax.text(
            0.03, 0.96, card, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7fafc", edgecolor="#cbd5e0"),
        )
        ax.set_title(f"{row['anchor_id']}  |  {row['short_name']}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Temperature (C)", fontsize=9.5)
        ax.set_ylabel("Specific Volume  V = 1/rho  (cm^3/g)", fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Polyimide MD Cooling Curves: V(T) -> Tg, CLTE & Chain Straightness", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    print(f"[已保存总结图表] {OUT_PNG}")


if __name__ == "__main__":
    main()
