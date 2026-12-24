#!/usr/bin/env python3
import glob
import json
import os
import numpy as np

RUNS = {
    "DP8_BI": "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01/stage4b_cooling_v3",
    "DP20_BI": "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_DP20/stage4b_cooling_v3",
    "DP20_BCC": "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/ANC_01/stage4b_cooling_v3",
}

def load_pts(d):
    if not os.path.isdir(d):
        return None
    pts = []
    for p in sorted(glob.glob(f"{d}/sample_T*K.dat")):
        T_nom = int(os.path.basename(p)[8:12])
        rows = []
        for l in open(p, encoding="utf-8"):
            s = l.strip()
            if not s or s.startswith("#"):
                continue
            rows.append([float(x) for x in s.split()])
        a = np.array(rows)
        # cols: step T P rho Vsp PE Lx [Evdw Epair]
        rho_m = a[:, 3].mean()
        vsp_m = a[:, 4].mean()
        vsp_sd = a[:, 4].std(ddof=1)
        # drift: second half - first half
        half = len(a) // 2
        vsp_drift = a[half:, 4].mean() - a[:half, 4].mean()
        pe_m = a[:, 5].mean()
        pts.append((T_nom, a[:, 1].mean(), rho_m, vsp_m, vsp_sd, vsp_drift, pe_m))
    return sorted(pts, key=lambda x: x[0])

data = {}
for name, path in RUNS.items():
    if not os.path.isdir(path):
        # try alternate subdir name
        alt = os.path.dirname(path)
        subs = [x for x in os.listdir(alt) if "stage4b" in x] if os.path.isdir(alt) else []
        print(f"[MISS] {name}: {path} (available: {subs})")
        if subs:
            path = os.path.join(alt, sorted(subs)[-1])
            print(f"  -> using {path}")
    pts = load_pts(path)
    data[name] = (path, pts)
    res_p = os.path.join(path, "stage4b_result.json")
    if os.path.exists(res_p):
        r = json.load(open(res_p, encoding="utf-8"))
        print(
            f"\n[{name}] Tg={r.get('md_tg_C')}±{r.get('md_tg_boot_sd_C')} C | "
            f"OLS={r.get('md_tg_ols_C')} | Hyp={r.get('md_tg_hyperbolic_C')} | "
            f"PE_Tg={r.get('md_tg_pe_C')} | Evdw_Tg={r.get('md_tg_evdw_C')} | "
            f"a_glass={r.get('alpha_V_glass_1e4_K')} | a_rubber={r.get('alpha_V_rubber_1e4_K')} | "
            f"t_hi={r.get('t_high_K')}K"
        )
        print(f"  trilinear: {r.get('trilinear_audit')}")

print("\n=== T_K (T_C) | rho: DP8_BI / DP20_BI / DP20_BCC | dV/dT (1e-4 cm3/g/K) DP20_BCC | vsp_drift_z DP20_BCC ===")
p_map = {k: {x[0]: x for x in v[1]} for k, v in data.items() if v[1]}
all_T = sorted(set().union(*[m.keys() for m in p_map.values()]))

def local_slope(m, T):
    # 5-point central or 3-point slope on Vsp
    Ts = [t for t in (T - 50, T - 25, T, T + 25, T + 50) if t in m]
    if len(Ts) < 3:
        return float("nan")
    xs = np.array(Ts, dtype=float)
    ys = np.array([m[t][3] for t in Ts], dtype=float)
    return float(np.polyfit(xs, ys, 1)[0] * 1e4)

for T in all_T:
    def fmt_rho(k):
        return f"{p_map[k][T][2]:.4f}" if k in p_map and T in p_map[k] else "  --  "
    s8 = local_slope(p_map["DP8_BI"], T) if "DP8_BI" in p_map else float("nan")
    s20b = local_slope(p_map["DP20_BI"], T) if "DP20_BI" in p_map else float("nan")
    s20c = local_slope(p_map["DP20_BCC"], T) if "DP20_BCC" in p_map else float("nan")
    dz = (p_map["DP20_BCC"][T][5] / p_map["DP20_BCC"][T][4]) if ("DP20_BCC" in p_map and T in p_map["DP20_BCC"] and p_map["DP20_BCC"][T][4] > 0) else float("nan")
    print(f"{T:4d} ({T-273.15:6.1f}C) | rho: {fmt_rho('DP8_BI')} / {fmt_rho('DP20_BI')} / {fmt_rho('DP20_BCC')} | slope(1e-4): {s8:5.2f} / {s20b:5.2f} / {s20c:5.2f} | drift_z(BCC)={dz:+.2f}")

# Check actual chain Rg and dihedral rigidity / PCFF barrier / bond lengths at 300K and 900K
print("\n=== PCFF dihedral/pair check on ANC_01_DP20_BCC ===")
p_audit = "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/ANC_01/step1_topo/prep_audit.json"
au = json.load(open(p_audit, encoding="utf-8"))
print("Whitelisted zero terms:", au["patch_audit"]["whitelisted_zero_terms"])
