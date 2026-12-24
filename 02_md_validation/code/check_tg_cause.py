#!/usr/bin/env python3
import glob
import os
import re
import numpy as np

print("=== 1. Check Dihedral Coeffs for ANC_01_DP20_BCC ===")
data_p = "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/ANC_01/step1_topo/ANC_01_pcff_patched.data"
txt = open(data_p, encoding="utf-8").read().splitlines()
in_d = False
for l in txt:
    s = l.strip()
    if s.startswith("Dihedral Coeffs"):
        in_d = True
        continue
    if in_d:
        if s.startswith(("Improper", "BondBond", "MiddleBond", "Atoms", "Masses")):
            break
        if s and any(k in s for k in ("cp-cp-o-cp", "o-cp-cp", "cp-o-cp", "cp-n_2", "n_2-c_1", "# 6")):
            print(" ", l)
print("--- Dihedral type #6 raw line ---")
for l in txt:
    if re.match(r"^\s*6\s+", l) and "o" in l:
        print(" ", l)

print("\n=== 2. Check V(T) bilinear fit sensitivity (trimming noisy endpoints) ===")
RUNS = {
    "DP8_BI": "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01/stage4b_cooling_v3",
    "DP20_BI": "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_DP20/stage4b_cooling_v3",
    "DP20_BCC": "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/ANC_01/stage4b_cooling_v3",
}

def load_xy(d):
    xs, ys, es = [], [], []
    for p in sorted(glob.glob(f"{d}/sample_T*K.dat")):
        rows = []
        for l in open(p, encoding="utf-8"):
            s = l.strip()
            if not s or s.startswith("#"):
                continue
            rows.append([float(x) for x in s.split()])
        a = np.array(rows)
        xs.append(a[:, 1].mean())
        ys.append(a[:, 4].mean())
        es.append(a[:, 4].std(ddof=1) / max(1.0, np.sqrt(len(a) / 10.0)))
    idx = np.argsort(xs)
    return np.array(xs)[idx], np.array(ys)[idx], np.array(es)[idx]

def fit_bilinear(x, y):
    best = None
    for tg in np.linspace(x.min() + 100, x.max() - 100, 400):
        X = np.column_stack([np.ones_like(x), x - tg, np.maximum(0.0, x - tg)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        if beta[2] <= 0:
            continue
        sse = float(np.sum((y - X @ beta) ** 2))
        if best is None or sse < best[0]:
            best = (sse, tg, beta[1], beta[1] + beta[2])
    return best

all_curves = {}
for name, d in RUNS.items():
    x, y, e = load_xy(d)
    all_curves[name] = (x, y)
    print(f"\n[{name}] (250..900K, mean_rho={1.0/y.mean():.4f})")
    for t_max in (900, 875, 850, 825, 800, 750):
        m = x <= t_max + 5
        res = fit_bilinear(x[m], y[m])
        if res:
            _, tg, s1, s2 = res
            print(f"  T<= {t_max}K: Tg = {tg-273.15:6.1f} C ({tg:5.1f} K) | s1={s1*1e4:.2f}, s2={s2*1e4:.2f}, ratio={s2/s1:.2f}")

# Average curve of DP20_BI + DP20_BCC (and all 3)
print("\n=== 3. Averaged V(T) curve (reducing single-seed noise) ===")
x_grid = np.arange(250.0, 901.0, 25.0)
for label, keys in [("DP20_BI+DP20_BCC", ["DP20_BI", "DP20_BCC"]), ("ALL_3_RUNS", ["DP8_BI", "DP20_BI", "DP20_BCC"])]:
    ym = np.mean([np.interp(x_grid, *all_curves[k]) for k in keys], axis=0)
    res = fit_bilinear(x_grid, ym)
    res850 = fit_bilinear(x_grid[x_grid <= 850], ym[x_grid <= 850])
    print(f"  [{label}] full(900K): Tg = {res[1]-273.15:.1f} C (s1={res[2]*1e4:.2f}, s2={res[3]*1e4:.2f}, ratio={res[3]/res[2]:.2f})")
    print(f"  [{label}] T<=850K   : Tg = {res850[1]-273.15:.1f} C (s1={res850[2]*1e4:.2f}, s2={res850[3]*1e4:.2f}, ratio={res850[3]/res850[2]:.2f})")
    # Compute 100K-window mean slopes
    print("  100K-window mean dV/dT (1e-4 cm3/g/K):")
    for t0 in (250, 350, 450, 550, 600, 650, 700, 750, 800):
        m = (x_grid >= t0) & (x_grid <= t0 + 100)
        sl = np.polyfit(x_grid[m], ym[m], 1)[0] * 1e4
        print(f"    {t0}-{t0+100}K ({t0-273.15:5.0f}-{t0-173.15:5.0f}C): {sl:.2f}")
