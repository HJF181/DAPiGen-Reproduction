#!/usr/bin/env python3
import glob, os
import numpy as np

def load_tv(s4b_dir):
    ts, vs = [], []
    for p in sorted(glob.glob(os.path.join(s4b_dir, "sample_T*K.dat"))):
        d = np.loadtxt(p, comments="#")
        if d.ndim == 1:
            d = d[None, :]
        ts.append(float(d[:, 1].mean()))
        vs.append(float(d[:, 4].mean()))
    order = np.argsort(ts)
    return np.array(ts)[order], np.array(vs)[order]

def fit_bilinear(T, V):
    best = (1e18, None, None, None)
    # search breakpoints with >=5 pts on each side
    for idx in range(4, len(T) - 4):
        tk = T[idx]
        X = np.column_stack([np.ones_like(T), T - tk, np.maximum(0.0, T - tk)])
        coef, *_ = np.linalg.lstsq(X, V, rcond=None)
        res = np.sum((V - X @ coef) ** 2)
        if res < best[0]:
            best = (res, tk, coef[1], coef[1] + coef[2])
    # refine continuously on [T[3], T[-4]]
    grid = np.linspace(T[4], T[-5], 500)
    for tk in grid:
        X = np.column_stack([np.ones_like(T), T - tk, np.maximum(0.0, T - tk)])
        coef, *_ = np.linalg.lstsq(X, V, rcond=None)
        res = np.sum((V - X @ coef) ** 2)
        if res < best[0]:
            best = (res, tk, coef[1], coef[1] + coef[2])
    ss_tot = np.sum((V - V.mean()) ** 2)
    return best[1] - 273.15, best[2] * 1e4, best[3] * 1e4, 1 - best[0] / ss_tot

for name, path in [
    ("DP20_BI", "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_DP20/stage4b_cooling_v3"),
    ("DP20_BCC", "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/ANC_01/stage4b_cooling_v3"),
]:
    T, V = load_tv(path)
    print(f"\n=== {name} window sensitivity (continuous OLS bilinear) ===")
    for tmax in [900, 850, 825, 800]:
        m = T <= (tmax + 2.0)
        tg, s1, s2, r2 = fit_bilinear(T[m], V[m])
        print(f"  [250..{tmax} K] (n={m.sum():2d}): Tg = {tg:6.2f} C | slope_g={s1:.3f}, slope_r={s2:.3f} (ratio={s2/s1:.2f}) | R2={r2:.5f}")
    # Also test excluding soft mid-zone / checking 2-line anchor fit ([250..475] vs [700..tmax])
    for tmax in [900, 850]:
        mg = T <= 480
        mr = (T >= 670) & (T <= tmax + 2)
        pg = np.polyfit(T[mg], V[mg], 1)
        pr = np.polyfit(T[mr], V[mr], 1)
        tk = (pr[1] - pg[1]) / (pg[0] - pr[0])
        print(f"  Asymptote [250..475] x [675..{tmax}]: Tg = {tk-273.15:6.2f} C | sg={pg[0]*1e4:.3f}, sr={pr[0]*1e4:.3f} (ratio={pr[0]/pg[0]:.2f})")
