#!/usr/bin/env python3
import math
import os
import shutil
import subprocess
import time

SQM = "/home/hanyi/miniconda3/envs/hjf_mdl/bin/sqm"
ROOT = "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc"

def parse_q(p):
    lines = open(p, encoding="utf-8").read().splitlines()
    st = max(i + 1 for i, l in enumerate(lines) if "Atom" in l and "Mulliken Charge" in l)
    qs = []
    for l in lines[st:]:
        s = l.strip()
        if not s or s.startswith("Total Mulliken"):
            break
        ps = s.split()
        if len(ps) >= 3 and ps[0].isdigit():
            qs.append(float(ps[2]))
    return qs

print("=== ANC_02 sqm.out tail ===")
for aid in ["ANC_02", "ANC_12"]:
    p = f"{ROOT}/{aid}/am1bcc_dp3/sqm.out"
    print(f"--- {aid} ({os.path.getsize(p) if os.path.exists(p) else 0} bytes) ---")
    if os.path.exists(p):
        lines = open(p, encoding="utf-8").read().splitlines()
        print("\n".join(lines[-15:]))

print("\n=== ANC_06 packmol.log tail ===")
plog = f"{ROOT}/ANC_06/step1_topo/packmol.log"
if os.path.exists(plog):
    lines = open(plog, encoding="utf-8").read().splitlines()
    print("\n".join(lines[-15:]))
pinp = f"{ROOT}/ANC_06/step1_topo/packmol.inp"
if os.path.exists(pinp):
    print("--- packmol.inp ---")
    print(open(pinp, encoding="utf-8").read())

print("\n=== Benchmark ANC_01: single-point (maxcyc=0) vs full opt (grms_tol=0.0005) ===")
tmp = "/tmp/test_am1_sp_check"
os.makedirs(tmp, exist_ok=True)
orig_in = "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_FF_COMPARE/work/sqm.in"
orig_out = "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_FF_COMPARE/work/sqm.out"
txt = open(orig_in, encoding="utf-8").read().replace("grms_tol=0.0005,", "grms_tol=0.0005, maxcyc=0,")
open(f"{tmp}/sqm.in", "w", encoding="utf-8").write(txt)
t0 = time.time()
subprocess.run([SQM, "-O", "-i", "sqm.in", "-o", "sqm.out"], cwd=tmp, check=True)
dt = time.time() - t0
q_opt = parse_q(orig_out)
q_sp = parse_q(f"{tmp}/sqm.out")
diffs = [abs(a - b) for a, b in zip(q_opt, q_sp)]
rmsd = math.sqrt(sum(d * d for d in diffs) / len(diffs))
max_i = max(range(len(diffs)), key=lambda i: diffs[i])
print(f"SP runtime: {dt:.2f} s | n={len(q_opt)}")
print(f"max_abs_diff = {diffs[max_i]:.4f} e (atom {max_i+1}: opt={q_opt[max_i]:+.4f}, sp={q_sp[max_i]:+.4f})")
print(f"mean_abs_diff = {sum(diffs)/len(diffs):.4f} e | RMSD = {rmsd:.4f} e")
shutil.rmtree(tmp)
