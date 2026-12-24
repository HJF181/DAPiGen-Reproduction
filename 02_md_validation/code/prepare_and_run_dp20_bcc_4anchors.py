#!/usr/bin/env python3
"""Mainline 4-anchor large-system runner: 10 chains x DP=20, PCFF (9-6 LJ) + AM1-BCC (DP=3).

Targets (in order): ANC_01 -> ANC_02 -> ANC_06 -> ANC_12
Output root (isolated, non-destructive): /home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/

Supports two clean modes:
  --mode prepare --anchors ANC_01
  --mode run     --anchors ANC_01,ANC_02,ANC_06,ANC_12
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, "/home/hanyi/HJF/PI_ClosedLoop/code")
import pcff_pipeline as pipe  # noqa: E402

CONDA_BIN = "/home/hanyi/miniconda3/envs/hjf_mdl/bin"
ANTECHAMBER = os.path.join(CONDA_BIN, "antechamber")
SQM = os.path.join(CONDA_BIN, "sqm")
AM1BCC = os.path.join(CONDA_BIN, "am1bcc")
BCCPARM = "/home/hanyi/miniconda3/envs/hjf_mdl/dat/antechamber/BCCPARM.DAT"
MPIRUN_BIN = pipe.MPIRUN_BIN
LMP_GPU_BIN = pipe.LMP_GPU_BIN

ANCHORS_CSV = "/home/hanyi/HJF/PI_ClosedLoop/data/phase1_anchors_12.csv"
OUT_ROOT = "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc"
REUSE_ANC01_BCC_AC = "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_FF_COMPARE/work/dp3_bcc.ac"

DEFAULT_ANCHORS = ["ANC_01", "ANC_02", "ANC_06", "ANC_12"]
DP = 20
N_CHAINS = 10
TOPO_SEED = 2026
S4A_SEED = 20261127
S4B_SUBDIR = "stage4b_cooling_v3"
T_HIGH_K = 900
MAX_V_RATIO = 1.12

EXPECTED_MASS = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "S": 32.06,
}


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: str, timeout: int = 1800, log_path: str | None = None) -> subprocess.CompletedProcess:
    log(f"RUN ({timeout}s cap): {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if log_path:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT tail:\n{proc.stdout[-1500:]}\nSTDERR tail:\n{proc.stderr[-1500:]}"
        )
    return proc


def load_anchors() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with open(ANCHORS_CSV, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[row["anchor_id"]] = row
    return out


def parse_ac_charges(ac_path: str) -> list[float]:
    charges: list[float] = []
    with open(ac_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("ATOM"):
                charges.append(float(line[54:64].strip()))
    return charges


def parse_sqm_mulliken_charges(sqm_out: str, n_expected: int) -> list[float]:
    text = open(sqm_out, "r", encoding="utf-8").read()
    if "Calculation Completed" not in text:
        raise RuntimeError(f"sqm.out did not finish cleanly: {sqm_out}")
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if "Atom" in line and "Mulliken Charge" in line:
            start = i + 1
    if start is None:
        raise RuntimeError(f"Mulliken Charge table not found in {sqm_out}")
    charges: list[float] = []
    for line in lines[start:]:
        s = line.strip()
        if not s or s.startswith("Total Mulliken"):
            break
        parts = s.split()
        if len(parts) >= 3 and parts[0].isdigit():
            charges.append(float(parts[2]))
    if len(charges) != n_expected:
        raise RuntimeError(f"Expected {n_expected} Mulliken charges, got {len(charges)}")
    return charges


def inject_charges_into_ac(in_ac: str, out_ac: str, charges: list[float]) -> None:
    idx = 0
    out_lines: list[str] = []
    with open(in_ac, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("ATOM"):
                out_lines.append(f"{line[:54]}{charges[idx]:10.6f}{line[64:]}")
                idx += 1
            else:
                out_lines.append(line)
    if idx != len(charges):
        raise RuntimeError(f"AC atom count mismatch: {idx} vs {len(charges)}")
    with open(out_ac, "w", encoding="utf-8") as f:
        f.writelines(out_lines)


def write_sqm_input_from_mol(mol: Chem.Mol, sqm_in_path: str, maxcyc: int = 0) -> None:
    """Write AM1 sqm.in (maxcyc=0 single-point on MMFF94 geometry to avoid soft-mode stalls)."""
    conf = mol.GetConformer()
    extra = f"maxcyc={maxcyc}, " if maxcyc is not None else ""
    lines = [
        "Run semi-empirical minimization",
        " &qmmm",
        f"    qm_theory='AM1', grms_tol=0.0005, {extra}",
        " scfconv=1.d-10, ndiis_attempts=700,   qmcharge=0,",
        " /",
    ]
    sym_cnt: dict[str, int] = defaultdict(int)
    for i in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(i)
        sym = atom.GetSymbol()
        z = atom.GetAtomicNum()
        sym_cnt[sym] += 1
        name = f"{sym}{sym_cnt[sym]}"
        pos = conf.GetAtomPosition(i)
        lines.append(f"{z:4d}    {name:<6s} {pos.x:11.4f}   {pos.y:11.4f}   {pos.z:11.4f}")
    with open(sqm_in_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def compute_dp3_bcc_charges(anchor_id: str, psmiles: str, bcc_dir: str) -> tuple[list[float], dict[str, Any]]:
    """Compute (or reuse for ANC_01) converged DP=3 AM1-BCC charges and map onto DP=20."""
    os.makedirs(bcc_dir, exist_ok=True)
    dp3_mol, dp3_meta = pipe.stitch_polymer_chain(psmiles, dp=3)
    n3 = dp3_mol.GetNumAtoms()
    dp3_bcc_ac = os.path.join(bcc_dir, "dp3_bcc.ac")
    reused = False

    if os.path.exists(dp3_bcc_ac):
        q3 = parse_ac_charges(dp3_bcc_ac)
        if len(q3) == n3:
            log(f"[{anchor_id}] Reusing existing local {dp3_bcc_ac} ({n3} atoms)")
            reused = True
    elif anchor_id == "ANC_01" and os.path.exists(REUSE_ANC01_BCC_AC):
        q3_ref = parse_ac_charges(REUSE_ANC01_BCC_AC)
        if len(q3_ref) == n3:
            shutil.copy2(REUSE_ANC01_BCC_AC, dp3_bcc_ac)
            # Verify atom order matches dp3_mol element-by-element
            atom_syms = []
            with open(dp3_bcc_ac, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("ATOM"):
                        name = line[12:17].strip()
                        sym = re.match(r"([A-Za-z]+)", name).group(1).capitalize()
                        atom_syms.append(sym)
            for i, sym in enumerate(atom_syms):
                exp = dp3_mol.GetAtomWithIdx(i).GetSymbol()
                if sym != exp:
                    raise RuntimeError(f"ANC_01 reuse element mismatch at {i}: {sym} vs {exp}")
            q3 = q3_ref
            reused = True
            log(f"[{anchor_id}] Reused verified converged ANC_01_FF_COMPARE dp3_bcc.ac ({n3} atoms)")
        else:
            raise RuntimeError(f"ANC_01 reuse size mismatch: {len(q3_ref)} vs {n3}")

    if not reused:
        log(f"[{anchor_id}] Computing standard AM1-BCC on DP=3 trimer ({n3} atoms)...")
        params = AllChem.ETKDGv3()
        params.randomSeed = TOPO_SEED
        rc = AllChem.EmbedMolecule(dp3_mol, params)
        if rc != 0:
            params.useRandomCoords = True
            rc = AllChem.EmbedMolecule(dp3_mol, params)
        if rc != 0:
            raise RuntimeError(f"[{anchor_id}] RDKit ETKDGv3 embed failed for DP=3")
        AllChem.MMFFOptimizeMolecule(dp3_mol, maxIters=500)
        dp3_sdf = os.path.join(bcc_dir, "dp3.sdf")
        Chem.MolToMolFile(dp3_mol, dp3_sdf)

        # Step 1: Fast bond-type / atom-type AC (no -c bcc, avoids 42-min hang)
        dp3_bt_ac = os.path.join(bcc_dir, "dp3_bt.ac")
        run_cmd(
            [
                ANTECHAMBER,
                "-i", "dp3.sdf", "-fi", "sdf",
                "-o", "dp3_bt.ac", "-fo", "ac",
                "-at", "gaff2", "-j", "5", "-nc", "0", "-pf", "y",
            ],
            cwd=bcc_dir,
            timeout=300,
            log_path=os.path.join(bcc_dir, "antechamber_bt.log"),
        )
        # Verify AC preserved atom count and element order
        ac_syms = []
        with open(dp3_bt_ac, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("ATOM"):
                    name = line[12:17].strip()
                    ac_syms.append(re.match(r"([A-Za-z]+)", name).group(1).capitalize())
        if len(ac_syms) != n3:
            raise RuntimeError(f"[{anchor_id}] dp3_bt.ac atom count mismatch: {len(ac_syms)} vs {n3}")
        for i, sym in enumerate(ac_syms):
            exp = dp3_mol.GetAtomWithIdx(i).GetSymbol()
            if sym != exp:
                raise RuntimeError(f"[{anchor_id}] dp3_bt.ac element mismatch at {i}: {sym} vs {exp}")

        # Step 2: Fast single-point AM1 (maxcyc=0) on MMFF94 geometry
        # Validated on ANC_01 DP=3: 5.3s vs 45m full opt, MAD=0.0095 e, RMSD=0.0133 e
        sqm_in = os.path.join(bcc_dir, "sqm.in")
        sqm_out = os.path.join(bcc_dir, "sqm.out")
        if os.path.exists(sqm_out) and "Calculation Completed" in open(sqm_out, "r", encoding="utf-8").read():
            log(f"[{anchor_id}] Reusing converged {sqm_out}")
        else:
            write_sqm_input_from_mol(dp3_mol, sqm_in, maxcyc=0)
            t_sqm = time.time()
            run_cmd(
                [SQM, "-O", "-i", "sqm.in", "-o", "sqm.out"],
                cwd=bcc_dir,
                timeout=600,
                log_path=os.path.join(bcc_dir, "sqm_stdout.log"),
            )
            log(f"[{anchor_id}] sqm AM1 (maxcyc=0) completed in {time.time() - t_sqm:.1f} s")

        q_am1 = parse_sqm_mulliken_charges(sqm_out, n3)
        dp3_am1_ac = os.path.join(bcc_dir, "dp3_am1.ac")
        inject_charges_into_ac(dp3_bt_ac, dp3_am1_ac, q_am1)

        # Step 3: Fast BCC increment lookup
        run_cmd(
            [AM1BCC, "-i", "dp3_am1.ac", "-o", "dp3_bcc.ac", "-f", "ac", "-p", BCCPARM, "-j", "1", "-s", "2"],
            cwd=bcc_dir,
            timeout=180,
            log_path=os.path.join(bcc_dir, "am1bcc.log"),
        )
        q3 = parse_ac_charges(dp3_bcc_ac)
        if len(q3) != n3:
            raise RuntimeError(f"[{anchor_id}] Expected {n3} BCC charges, got {len(q3)}")

    dp3_net = float(sum(q3))
    if abs(dp3_net) > 0.05:
        raise RuntimeError(f"[{anchor_id}] Abnormal DP=3 AM1-BCC net charge: {dp3_net:.6f} e")

    # Map DP=3 -> DP=20 by exact (unit_idx, local_key, symbol)
    dp20_mol, dp20_meta = pipe.stitch_polymer_chain(psmiles, dp=DP)
    n20 = dp20_mol.GetNumAtoms()

    q3_by_role: dict[tuple[Any, Any, str], float] = {}
    for i, m in enumerate(dp3_meta):
        key = (m["unit_idx"], m["local_key"], m["symbol"])
        if key in q3_by_role:
            raise RuntimeError(f"[{anchor_id}] Duplicate dp3_meta key: {key}")
        q3_by_role[key] = q3[i]

    q20_raw: list[float] = []
    for i, m in enumerate(dp20_meta):
        u_idx = m["unit_idx"]
        src_u = 0 if u_idx == 0 else (2 if u_idx == (DP - 1) else 1)
        key = (src_u, m["local_key"], m["symbol"])
        if key not in q3_by_role:
            raise RuntimeError(f"[{anchor_id}] Missing mapping key at DP=20 atom {i}: {key}")
        q20_raw.append(q3_by_role[key])

    raw_net = float(sum(q20_raw))
    drift_per_atom = raw_net / n20
    q20_neut = [round(q - drift_per_atom, 6) for q in q20_raw]
    # Exact .6f neutrality on atom with largest |q|
    idx_adj = max(range(n20), key=lambda k: abs(q20_neut[k]))
    q20_neut[idx_adj] = round(q20_neut[idx_adj] - sum(q20_neut), 6)
    final_net = float(sum(q20_neut))
    if abs(final_net) > 1e-12:
        raise RuntimeError(f"[{anchor_id}] Neutrality enforcement failed: {final_net}")

    info = {
        "reused_dp3_bcc": reused,
        "sqm_mode": (
            "reused_full_opt(grms_tol=0.0005)"
            if reused
            else "single_point(maxcyc=0)_on_MMFF94 (ANC_01 benchmark: MAD=0.0095 e, RMSD=0.0133 e)"
        ),
        "dp3_n_atoms": n3,
        "dp3_net_q": round(dp3_net, 6),
        "dp3_q_min": round(float(min(q3)), 4),
        "dp3_q_max": round(float(max(q3)), 4),
        "dp20_n_atoms": n20,
        "dp20_raw_net_q": round(raw_net, 6),
        "dp20_shift_per_atom": round(drift_per_atom, 6),
        "dp20_final_net_q": final_net,
        "dp3_bcc_ac_sha256": sha256_file(dp3_bcc_ac),
    }
    log(
        f"[{anchor_id}] DP=3 ({n3}) -> DP=20 ({n20}): raw_net={raw_net:+.6f} e, "
        f"shift={drift_per_atom:+.6f} e/atom, final_net={final_net:.2e} e"
    )
    return q20_neut, dp20_mol, info


def replace_charges_in_lammps_data(
    data_path: str,
    q_chain: list[float],
    chain_mol: Chem.Mol,
    expected_total_atoms: int,
) -> dict[str, Any]:
    """Replace charges in a PCFF LAMMPS data file (backup BI version as .bi.bak)."""
    bak_path = data_path + ".bi.bak"
    if not os.path.exists(bak_path):
        shutil.copy2(data_path, bak_path)

    n_per_chain = len(q_chain)
    with open(bak_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    type_to_label: dict[int, str] = {}
    type_to_mass: dict[int, float] = {}
    in_masses = False
    for line in lines:
        s = line.strip()
        if s == "Masses":
            in_masses = True
            continue
        if in_masses:
            if s.startswith(("Pair", "Bond", "Angle", "Dihedral", "Improper", "Atoms")):
                break
            if s:
                m = re.match(r"(\d+)\s+([0-9.eE+-]+)\s*#?\s*(\S*)", s)
                if m:
                    tid = int(m.group(1))
                    type_to_mass[tid] = float(m.group(2))
                    type_to_label[tid] = m.group(3)

    out_lines: list[str] = []
    in_atoms = False
    replaced = 0
    old_q_by_type: dict[str, list[float]] = defaultdict(list)
    new_q_by_type: dict[str, list[float]] = defaultdict(list)
    old_total_q = 0.0
    new_total_q = 0.0

    for line in lines:
        s = line.strip()
        if s.startswith("Atoms"):
            in_atoms = True
            out_lines.append(line)
            continue
        if in_atoms:
            if s.startswith(("Velocities", "Bonds", "Angles", "Dihedrals", "Impropers")):
                in_atoms = False
                out_lines.append(line)
                continue
            if s:
                p = s.split()
                aid = int(p[0])
                mol = int(p[1])
                atype = int(p[2])
                q_old = float(p[3])
                local_idx = (aid - 1) % n_per_chain
                q_new = q_chain[local_idx]
                if aid <= n_per_chain:
                    sym = chain_mol.GetAtomWithIdx(local_idx).GetSymbol()
                    exp_m = EXPECTED_MASS[sym]
                    got_m = type_to_mass[atype]
                    if abs(got_m - exp_m) > 0.08:
                        raise RuntimeError(
                            f"Element mass mismatch in {data_path} atom {aid}: mass={got_m}, expected {sym}={exp_m}"
                        )
                tlabel = type_to_label.get(atype, f"type{atype}")
                old_q_by_type[tlabel].append(q_old)
                new_q_by_type[tlabel].append(q_new)
                old_total_q += q_old
                new_total_q += q_new
                tail = " ".join(p[7:])
                out_lines.append(
                    f"{aid:6d} {mol:4d} {atype:4d} {q_new:12.6f} "
                    f"{float(p[4]):14.8f} {float(p[5]):14.8f} {float(p[6]):14.8f} {tail}\n"
                )
                replaced += 1
                continue
        out_lines.append(line)

    if replaced != expected_total_atoms:
        raise RuntimeError(f"Atom count mismatch in {data_path}: replaced {replaced} vs {expected_total_atoms}")

    with open(data_path, "w", encoding="utf-8") as f:
        f.writelines(out_lines)

    comp = {}
    for tname in sorted(old_q_by_type.keys()):
        mo = float(np.mean(old_q_by_type[tname]))
        mn = float(np.mean(new_q_by_type[tname]))
        comp[tname] = {
            "bi_mean": round(mo, 4),
            "bcc_mean": round(mn, 4),
            "diff": round(mn - mo, 4),
            "n": len(old_q_by_type[tname]),
        }
    return {
        "bak_path": bak_path,
        "replaced_atoms": replaced,
        "old_total_q": round(old_total_q, 6),
        "new_total_q": round(new_total_q, 8),
        "charge_comp": comp,
    }


def run_lammps_dryrun(data_path: str, work_dir: str, tag: str) -> dict[str, Any]:
    """Run 0-step GPU LAMMPS check verifying zero warnings and zero errors."""
    in_file = os.path.join(work_dir, f"dryrun_{tag}.in")
    log_file = os.path.join(work_dir, f"dryrun_{tag}.log")
    txt = f"""units real
atom_style full
boundary p p p
pair_style lj/class2/coul/long 10.0
pair_modify mix sixthpower tail yes
bond_style class2
angle_style class2
dihedral_style class2
improper_style class2
special_bonds lj/coul 0.0 0.0 1.0
read_data {data_path}
kspace_style pppm 1.0e-4
neighbor 2.0 bin
thermo_style custom step temp press density vol pe evdwl ecoul elong etotal
run 0
"""
    with open(in_file, "w", encoding="utf-8") as f:
        f.write(txt)
    run_cmd(
        [MPIRUN_BIN, "-np", "4", LMP_GPU_BIN, "-sf", "gpu", "-pk", "gpu", "1", "binsize", "6.0", "-in", in_file, "-log", log_file],
        cwd=work_dir,
        timeout=300,
    )
    log_txt = open(log_file, "r", encoding="utf-8").read()
    warnings = [
        l.strip()
        for l in log_txt.splitlines()
        if "WARNING" in l and "No fixes with time integration" not in l
    ]
    errors = [l.strip() for l in log_txt.splitlines() if "ERROR" in l]
    if errors:
        raise RuntimeError(f"Dry-run errors for {data_path}: {errors}")
    # Extract step 0 thermo line
    step0 = None
    lines = log_txt.splitlines()
    for i, l in enumerate(lines):
        if l.strip().startswith("Step ") and "Density" in l and i + 1 < len(lines):
            vals = lines[i + 1].split()
            if len(vals) >= 10 and vals[0] == "0":
                step0 = {
                    "density": float(vals[3]),
                    "vol": float(vals[4]),
                    "pe": float(vals[5]),
                    "evdwl": float(vals[6]),
                    "ecoul": float(vals[7]),
                    "elong": float(vals[8]),
                    "etotal": float(vals[9]),
                }
                break
    return {
        "dryrun_ok": len(errors) == 0 and len(warnings) == 0 and step0 is not None,
        "warnings": warnings,
        "errors": errors,
        "step0_thermo": step0,
        "dryrun_log": log_file,
    }


def verify_stage4a_template_patched() -> bool:
    src = open("/home/hanyi/HJF/PI_ClosedLoop/code/pcff_pipeline.py", "r", encoding="utf-8").read()
    ok = all(k in src for k in ("f1a all npt", "f1d all npt", "f2a all npt", "f2d all npt"))
    if not ok:
        raise RuntimeError("pcff_pipeline.py missing chunked S4A_01/S4A_02 pppm/gpu grid-refresh patch!")
    return ok


def prepare_one_anchor(anchor_id: str, row: dict[str, str]) -> dict[str, Any]:
    anchor_dir = os.path.join(OUT_ROOT, anchor_id)
    topo_dir = os.path.join(anchor_dir, "step1_topo")
    audit_path = os.path.join(topo_dir, "prep_audit.json")
    fail_flag = os.path.join(anchor_dir, "prep_failed.flag")

    if os.path.exists(audit_path):
        prev = json.load(open(audit_path, "r", encoding="utf-8"))
        if prev.get("dryrun_ok"):
            log(f"[{anchor_id}] Already prepared & dry-run validated. Skipping.")
            return prev

    if os.path.exists(fail_flag):
        os.remove(fail_flag)

    t0 = time.time()
    psmiles = row["psmiles"]
    log(f"[{anchor_id}] === PREPARE START ({row['short_name']}, {N_CHAINS}x DP={DP}) ===")
    os.makedirs(topo_dir, exist_ok=True)
    verify_stage4a_template_patched()

    try:
        # 1. Build PCFF topology box (10 chains x DP=20)
        topo_meta_path = os.path.join(topo_dir, "topo_meta.json")
        if os.path.exists(topo_meta_path) and os.path.exists(
            os.path.join(topo_dir, f"{anchor_id}_pcff_patched.data")
        ):
            log(f"[{anchor_id}] Reusing existing step1_topo/topo_meta.json")
            topo_meta = json.load(open(topo_meta_path, "r", encoding="utf-8"))
        else:
            orig_run_cmd = pipe.run_cmd

            def _run_cmd_with_packmol_retry(cmd, cwd=None, stdin_path=None, log_path=None, **kwargs):
                try:
                    return orig_run_cmd(cmd, cwd=cwd, stdin_path=stdin_path, log_path=log_path, **kwargs)
                except RuntimeError as exc:
                    if (
                        cmd
                        and cmd[0] == pipe.PACKMOL_BIN
                        and stdin_path
                        and os.path.exists(stdin_path)
                        and "173" in str(exc)
                    ):
                        inp_txt = open(stdin_path, "r", encoding="utf-8").read()
                        m = re.search(r"inside box\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", inp_txt)
                        if m:
                            old_hi = float(m.group(4))
                            new_hi = max(old_hi + 80.0, 220.0)
                            new_txt = re.sub(
                                r"inside box\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+",
                                f"inside box 2.50 2.50 2.50 {new_hi:.2f} {new_hi:.2f} {new_hi:.2f}",
                                inp_txt,
                            )
                            new_txt = re.sub(r"tolerance\s+[0-9.]+", "tolerance 2.0", new_txt)
                            with open(stdin_path, "w", encoding="utf-8") as f:
                                f.write(new_txt)
                            log(f"[{anchor_id}] PACKMOL rc=173 -> retrying with expanded box {new_hi:.1f} A")
                            return orig_run_cmd(cmd, cwd=cwd, stdin_path=stdin_path, log_path=log_path, **kwargs)
                    raise

            # Pre-expand ANC_06 packmol box if we already saw STOP 173 (faster than waiting 11 min)
            def _run_cmd_smart(cmd, cwd=None, stdin_path=None, log_path=None, **kwargs):
                if cmd and cmd[0] == pipe.PACKMOL_BIN and stdin_path and os.path.exists(stdin_path):
                    inp_txt = open(stdin_path, "r", encoding="utf-8").read()
                    m = re.search(r"inside box\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)", inp_txt)
                    if m and float(m.group(1)) < 180.0:
                        new_hi = 220.0
                        new_txt = re.sub(
                            r"inside box\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+",
                            f"inside box 2.50 2.50 2.50 {new_hi:.2f} {new_hi:.2f} {new_hi:.2f}",
                            inp_txt,
                        )
                        with open(stdin_path, "w", encoding="utf-8") as f:
                            f.write(new_txt)
                        log(f"[{anchor_id}] Expanding initial PACKMOL box {float(m.group(1)):.1f} -> {new_hi:.1f} A to prevent overlap")
                return _run_cmd_with_packmol_retry(cmd, cwd=cwd, stdin_path=stdin_path, log_path=log_path, **kwargs)

            pipe.run_cmd = _run_cmd_smart
            try:
                topo_meta = pipe.build_pcff_box(
                    mol_id=anchor_id,
                    psmiles=psmiles,
                    work_dir=anchor_dir,
                    dp=DP,
                    n_chains=N_CHAINS,
                    seed=TOPO_SEED,
                    strict_audit=True,
                )
            finally:
                pipe.run_cmd = orig_run_cmd

        # 2. Compute/reuse DP=3 AM1-BCC charges & map to DP=20
        bcc_dir = os.path.join(anchor_dir, "am1bcc_dp3")
        q20, dp20_mol, bcc_info = compute_dp3_bcc_charges(anchor_id, psmiles, bcc_dir)

        n_per_chain = topo_meta["n_atoms_per_chain"]
        total_atoms = topo_meta["total_atoms"]
        if len(q20) != n_per_chain:
            raise RuntimeError(f"[{anchor_id}] q20 len {len(q20)} != n_per_chain {n_per_chain}")

        # 3. Replace charges in BOTH 10-chain box AND single-chain CED template
        box_data = topo_meta["patched_data_path"]
        single_data = topo_meta["single_chain_data_path"]
        box_rep = replace_charges_in_lammps_data(box_data, q20, dp20_mol, total_atoms)
        single_rep = replace_charges_in_lammps_data(single_data, q20, dp20_mol, n_per_chain)

        # 4. Update topo_meta.json with AM1-BCC audit record
        topo_meta["charge_method"] = "AM1-BCC(DP3)"
        topo_meta["net_charge_chain_bi"] = topo_meta.get("net_charge_chain")
        topo_meta["net_charge_chain"] = bcc_info["dp20_final_net_q"]
        topo_meta["am1bcc_info"] = bcc_info
        with open(topo_meta_path, "w", encoding="utf-8") as f:
            json.dump(topo_meta, f, indent=2)

        # 5. LAMMPS GPU run 0 dry-run check
        dry_box = run_lammps_dryrun(box_data, topo_dir, "box_bcc")
        if not dry_box["dryrun_ok"]:
            raise RuntimeError(f"[{anchor_id}] Box dry-run failed or warned: {dry_box}")

        audit = {
            "anchor_id": anchor_id,
            "short_name": row["short_name"],
            "psmiles": psmiles,
            "dp": DP,
            "n_chains": N_CHAINS,
            "n_atoms_per_chain": n_per_chain,
            "total_atoms": total_atoms,
            "force_field": (
                "PCFF (9-6 LJ) + AM1-BCC (DP=3, full AM1 opt)"
                if bcc_info["reused_dp3_bcc"]
                else "PCFF (9-6 LJ) + AM1-BCC (DP=3, MMFF94 + AM1 maxcyc=0)"
            ),
            "topo_seed": TOPO_SEED,
            "s4a_seed": S4A_SEED,
            "t_high_K": T_HIGH_K,
            "max_v_ratio": MAX_V_RATIO,
            "s4b_subdir": S4B_SUBDIR,
            "patch_audit": topo_meta["patch_audit"],
            "am1bcc_info": bcc_info,
            "box_charge_replace": {
                "old_total_q": box_rep["old_total_q"],
                "new_total_q": box_rep["new_total_q"],
                "charge_comp": box_rep["charge_comp"],
            },
            "single_charge_replace": {
                "old_total_q": single_rep["old_total_q"],
                "new_total_q": single_rep["new_total_q"],
            },
            "dryrun_ok": dry_box["dryrun_ok"],
            "dryrun_warnings": dry_box["warnings"],
            "dryrun_errors": dry_box["errors"],
            "dryrun_step0_thermo": dry_box["step0_thermo"],
            "sha256": {
                "box_data_bcc": sha256_file(box_data),
                "box_data_bi_bak": sha256_file(box_rep["bak_path"]),
                "single_data_bcc": sha256_file(single_data),
                "single_data_bi_bak": sha256_file(single_rep["bak_path"]),
            },
            "prep_elapsed_sec": round(time.time() - t0, 1),
            "prepared_at": now_str(),
        }
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
        log(f"[{anchor_id}] === PREPARE OK ({total_atoms} atoms, 0 warn, 0 err, {audit['prep_elapsed_sec']}s) ===")
        return audit
    except Exception as exc:
        with open(fail_flag, "w", encoding="utf-8") as f:
            f.write(f"{now_str()}\n{exc}\n{traceback.format_exc()}\n")
        raise


def write_global_summary(anchor_ids: list[str], anchors_map: dict[str, dict[str, str]]) -> None:
    rows = []
    progress = {"updated_at": now_str(), "out_root": OUT_ROOT, "anchors": {}}
    for aid in anchor_ids:
        adir = os.path.join(OUT_ROOT, aid)
        audit_p = os.path.join(adir, "step1_topo", "prep_audit.json")
        s4a_p = os.path.join(adir, "stage4a_equil", "stage4a_features.json")
        s4b_p = os.path.join(adir, S4B_SUBDIR, "stage4b_result.json")
        info = anchors_map[aid]
        rec: dict[str, Any] = {
            "anchor_id": aid,
            "short_name": info["short_name"],
            "exp_tg_c": info["exp_tg_c"],
            "exp_clte_ppm": info["exp_clte_ppm"],
            "status": "PENDING",
        }
        if os.path.exists(audit_p):
            au = json.load(open(audit_p, "r", encoding="utf-8"))
            rec["total_atoms"] = au["total_atoms"]
            rec["dryrun_ok"] = au["dryrun_ok"]
            rec["status"] = "PREPARED" if au["dryrun_ok"] else "PREP_FAIL"
        if os.path.exists(s4a_p):
            s4a = json.load(open(s4a_p, "r", encoding="utf-8"))
            rec["rho_300K_s4a"] = s4a.get("rho_300K_g_cm3")
            rec["ffv_300K"] = s4a.get("ffv_300K")
            rec["ced_j_cm3"] = s4a.get("ced_j_cm3")
            rec["s4a_wall_sec"] = s4a.get("stage4a_wall_sec")
            rec["status"] = "STAGE4A_DONE"
        if os.path.exists(s4b_p):
            s4b = json.load(open(s4b_p, "r", encoding="utf-8"))
            rec["md_tg_C"] = s4b.get("md_tg_C")
            rec["md_tg_se_C"] = s4b.get("md_tg_se_C")
            rec["md_tg_ols_C"] = s4b.get("md_tg_ols_C")
            rec["md_tg_hyperbolic_C"] = s4b.get("md_tg_hyperbolic_C")
            rec["clte_iso_ppm"] = s4b.get("CLTE_md_iso_bilinear_ppm")
            rec["rho_cooled_300K"] = s4b.get("rho_cooled_300K_g_cm3")
            rec["s4b_wall_sec"] = s4b.get("stage4b_wall_sec")
            rec["status"] = "COMPLETE"
        progress["anchors"][aid] = rec
        rows.append(rec)

    with open(os.path.join(OUT_ROOT, "dp20_bcc_progress.json"), "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)

    fieldnames = [
        "anchor_id", "short_name", "status", "total_atoms",
        "exp_tg_c", "md_tg_C", "md_tg_se_C", "md_tg_ols_C", "md_tg_hyperbolic_C",
        "exp_clte_ppm", "clte_iso_ppm", "rho_300K_s4a", "rho_cooled_300K",
        "ffv_300K", "ced_j_cm3", "s4a_wall_sec", "s4b_wall_sec",
    ]
    with open(os.path.join(OUT_ROOT, "dp20_bcc_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def wait_for_prep(anchor_id: str, max_wait_sec: int = 21600) -> bool:
    anchor_dir = os.path.join(OUT_ROOT, anchor_id)
    audit_path = os.path.join(anchor_dir, "step1_topo", "prep_audit.json")
    fail_flag = os.path.join(anchor_dir, "prep_failed.flag")
    t0 = time.time()
    waited = False
    while True:
        if os.path.exists(audit_path):
            au = json.load(open(audit_path, "r", encoding="utf-8"))
            if au.get("dryrun_ok"):
                if waited:
                    log(f"[{anchor_id}] Background prepare finished cleanly.")
                return True
            log(f"[{anchor_id}] prep_audit.json exists but dryrun_ok=False!")
            return False
        if os.path.exists(fail_flag):
            log(f"[{anchor_id}] prep_failed.flag detected! Skipping anchor.")
            return False
        if time.time() - t0 > max_wait_sec:
            log(f"[{anchor_id}] Timed out waiting for prepare ({max_wait_sec}s).")
            return False
        if not waited:
            log(f"[{anchor_id}] Waiting for background prepare (polling every 30s)...")
            waited = True
        time.sleep(30)


def run_queue(anchor_ids: list[str], anchors_map: dict[str, dict[str, str]]) -> None:
    os.makedirs(OUT_ROOT, exist_ok=True)
    verify_stage4a_template_patched()
    log(f"=== MAINLINE 4-ANCHOR QUEUE START: {anchor_ids} ({N_CHAINS}x DP={DP}, PCFF+AM1-BCC) ===")
    write_global_summary(anchor_ids, anchors_map)

    for aid in anchor_ids:
        adir = os.path.join(OUT_ROOT, aid)
        s4a_json = os.path.join(adir, "stage4a_equil", "stage4a_features.json")
        s4b_json = os.path.join(adir, S4B_SUBDIR, "stage4b_result.json")

        if os.path.exists(s4a_json) and os.path.exists(s4b_json):
            log(f"[{aid}] Stage 4A & Stage 4B v3 already complete. Skipping.")
            continue

        if not wait_for_prep(aid):
            log(f"[{aid}] PREP UNAVAILABLE — moving to next anchor.")
            continue

        try:
            if not os.path.exists(s4a_json):
                log(f"[{aid}] >>> Starting Stage 4A (seed={S4A_SEED}, chunked pppm/gpu)...")
                feats = pipe.run_stage4a(adir, seed=S4A_SEED)
                log(
                    f"[{aid}] <<< Stage 4A DONE in {feats.get('stage4a_wall_sec')} s | "
                    f"rho_300K={feats.get('rho_300K_g_cm3')} | CED={feats.get('ced_j_cm3')}"
                )
                write_global_summary(anchor_ids, anchors_map)
            else:
                log(f"[{aid}] Stage 4A already complete. Proceeding to Stage 4B v3.")

            if not os.path.exists(s4b_json):
                log(f"[{aid}] >>> Starting Stage 4B v3 (T_high={T_HIGH_K} K, max_v_ratio={MAX_V_RATIO})...")
                res = pipe.run_stage4b(
                    adir,
                    t_high=T_HIGH_K,
                    max_v_ratio=MAX_V_RATIO,
                    s4b_subdir=S4B_SUBDIR,
                )
                log(
                    f"[{aid}] <<< Stage 4B v3 DONE in {res.get('stage4b_wall_sec')} s | "
                    f"Tg={res.get('md_tg_C')}±{res.get('md_tg_se_C')} C | "
                    f"OLS={res.get('md_tg_ols_C')} C | Hyp={res.get('md_tg_hyperbolic_C')} C | "
                    f"rho_cool={res.get('rho_cooled_300K_g_cm3')}"
                )
                write_global_summary(anchor_ids, anchors_map)
        except Exception as exc:
            log(f"[{aid}] ERROR during MD run: {exc}")
            log(traceback.format_exc())
            with open(os.path.join(adir, "run_failed.flag"), "w", encoding="utf-8") as f:
                f.write(f"{now_str()}\n{exc}\n{traceback.format_exc()}\n")
            write_global_summary(anchor_ids, anchors_map)

    log("=== MAINLINE 4-ANCHOR QUEUE FINISHED ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prepare", "run"], required=True)
    parser.add_argument("--anchors", default=",".join(DEFAULT_ANCHORS))
    args = parser.parse_args()

    anchor_ids = [a.strip() for a in args.anchors.split(",") if a.strip()]
    anchors_map = load_anchors()
    for aid in anchor_ids:
        if aid not in anchors_map:
            raise KeyError(f"Unknown anchor_id: {aid}")

    os.makedirs(OUT_ROOT, exist_ok=True)
    if args.mode == "prepare":
        failed = []
        for aid in anchor_ids:
            try:
                prepare_one_anchor(aid, anchors_map[aid])
            except Exception as exc:
                log(f"[{aid}] PREPARE FAILED: {exc}")
                log(traceback.format_exc())
                failed.append(aid)
        write_global_summary(DEFAULT_ANCHORS, anchors_map)
        if failed:
            sys.exit(1)
    else:
        run_queue(anchor_ids, anchors_map)


if __name__ == "__main__":
    main()
