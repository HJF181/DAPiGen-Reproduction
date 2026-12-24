#!/usr/bin/env python3
"""Prepare apples-to-apples force-field comparison for ANC_01 (Kapton, 12x DP=8, 3768 atoms).

Creates two independent subdirectories under /home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_FF_COMPARE:
  - B_pcff_bcc  : Identical PCFF topology/9-6 LJ + AM1-BCC charges (from DP=3 trimer)
  - C_gaff2_bcc : GAFF2 (12-6 LJ) topology + identical AM1-BCC charges + identical initial coordinates

Does NOT modify any original ANC_01 files.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, "/home/hanyi/HJF/PI_ClosedLoop/code")
from pcff_pipeline import stitch_polymer_chain as build_oligomer_mol  # noqa: E402

CONDA_BIN = "/home/hanyi/miniconda3/envs/hjf_mdl/bin"
ANTECHAMBER = os.path.join(CONDA_BIN, "antechamber")
PARMCHK2 = os.path.join(CONDA_BIN, "parmchk2")
TLEAP = os.path.join(CONDA_BIN, "tleap")

ORIG_DIR = "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01"
ORIG_DATA = os.path.join(ORIG_DIR, "step1_topo", "ANC_01_pcff_patched.data")
ORIG_SDF = os.path.join(ORIG_DIR, "step1_topo", "chain_dp8.sdf")
ORIG_S4A_IN = os.path.join(ORIG_DIR, "stage4a_equil", "in.stage4a_pcff")
ORIG_META = os.path.join(ORIG_DIR, "step1_topo", "topo_meta.json")

OUT_ROOT = "/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_FF_COMPARE"
WORK_DIR = os.path.join(OUT_ROOT, "work")
B_DIR = os.path.join(OUT_ROOT, "B_pcff_bcc")
C_DIR = os.path.join(OUT_ROOT, "C_gaff2_bcc")

PSMILES = "*c1ccc(Oc2ccc(-n3c(=O)c4cc5c(=O)n(*)c(=O)c5cc4c3=O)cc2)cc1"
N_CHAINS = 12
N_ATOMS_CHAIN = 314
N_ATOMS_TOTAL = N_CHAINS * N_ATOMS_CHAIN


def run_cmd(cmd: list[str], cwd: str) -> None:
    print(f"[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_mol2_charges(mol2_path: str) -> tuple[list[str], list[float], list[str]]:
    """Return (atom_names, charges, atom_types) in file order."""
    names, charges, types = [], [], []
    in_atoms = False
    with open(mol2_path, "r") as f:
        for line in f:
            s = line.strip()
            if s.startswith("@<TRIPOS>ATOM"):
                in_atoms = True
                continue
            if s.startswith("@<TRIPOS>"):
                in_atoms = False
                continue
            if in_atoms and s:
                parts = s.split()
                names.append(parts[1])
                types.append(parts[5])
                charges.append(float(parts[8]))
    return names, charges, types


def write_mol2_with_charges(in_mol2: str, out_mol2: str, charges: list[float]) -> None:
    idx = 0
    in_atoms = False
    out_lines = []
    with open(in_mol2, "r") as f:
        for line in f:
            s = line.strip()
            if s.startswith("@<TRIPOS>ATOM"):
                in_atoms = True
                out_lines.append(line)
                continue
            if s.startswith("@<TRIPOS>"):
                in_atoms = False
                out_lines.append(line)
                continue
            if in_atoms and s:
                # Replace the last whitespace-delimited field (charge)
                parts = line.rstrip("\n").split()
                assert len(parts) >= 9, f"Unexpected mol2 atom line: {line}"
                prefix = line.rstrip("\n")
                # Rebuild cleanly in standard mol2 spacing
                out_lines.append(
                    f"{int(parts[0]):7d} {parts[1]:<8s} {float(parts[2]):10.4f} "
                    f"{float(parts[3]):10.4f} {float(parts[4]):10.4f} {parts[5]:<8s} "
                    f"{int(parts[6]):4d} {parts[7]:<6s} {charges[idx]:10.6f}\n"
                )
                idx += 1
            else:
                out_lines.append(line)
    assert idx == len(charges), f"mol2 atom count mismatch: {idx} vs {len(charges)}"
    with open(out_mol2, "w") as f:
        f.writelines(out_lines)


AM1BCC = os.path.join(CONDA_BIN, "am1bcc")
BCCPARM = "/home/hanyi/miniconda3/envs/hjf_mdl/dat/antechamber/BCCPARM.DAT"


def parse_sqm_mulliken_charges(sqm_out: str, n_expected: int) -> list[float]:
    """Extract converged Mulliken charges from AmberTools sqm.out."""
    lines = open(sqm_out, "r").read().splitlines()
    start = None
    for i, l in enumerate(lines):
        if "Atom" in l and "Mulliken Charge" in l:
            start = i + 1
    assert start is not None, "Mulliken Charge section not found in sqm.out"
    charges = []
    for l in lines[start:]:
        s = l.strip()
        if not s or s.startswith("Total Mulliken"):
            break
        parts = s.split()
        if len(parts) >= 3 and parts[0].isdigit():
            charges.append(float(parts[2]))
    assert len(charges) == n_expected, f"Expected {n_expected} Mulliken charges, got {len(charges)}"
    return charges


def inject_charges_into_ac(in_ac: str, out_ac: str, charges: list[float]) -> None:
    """Write charges into fixed-width AmberTools AC ATOM lines (cols 54-64)."""
    idx = 0
    out_lines = []
    for line in open(in_ac, "r"):
        if line.startswith("ATOM"):
            # Standard AC format: ATOM(0:4) ... X Y Z(30:54) charge(54:64) type(...)
            out_lines.append(f"{line[:54]}{charges[idx]:10.6f}{line[64:]}")
            idx += 1
        else:
            out_lines.append(line)
    assert idx == len(charges), f"AC atom count mismatch: {idx} vs {len(charges)}"
    with open(out_ac, "w") as f:
        f.writelines(out_lines)


def parse_ac_charges(ac_path: str) -> list[float]:
    charges = []
    for line in open(ac_path, "r"):
        if line.startswith("ATOM"):
            charges.append(float(line[54:64].strip()))
    return charges


def build_trimer_bcc_charges() -> tuple[list[float], dict]:
    """Compute AM1-BCC charges on DP=3 trimer (reusing converged sqm.out) and map to DP=8 chain."""
    os.makedirs(WORK_DIR, exist_ok=True)
    dp3_mol, dp3_meta = build_oligomer_mol(PSMILES, dp=3)
    n3 = dp3_mol.GetNumAtoms()
    print(f"DP=3 trimer generated: {n3} atoms")

    dp3_bcc_ac = os.path.join(WORK_DIR, "dp3_bcc.ac")
    sqm_out = os.path.join(WORK_DIR, "sqm.out")
    bt_ac = os.path.join(WORK_DIR, "ANTECHAMBER_BOND_TYPE.AC")
    if os.path.exists(dp3_bcc_ac):
        q3 = parse_ac_charges(dp3_bcc_ac)
    elif os.path.exists(sqm_out) and os.path.exists(bt_ac):
        print("[REUSE] Converged sqm.out + ANTECHAMBER_BOND_TYPE.AC found -> running fast am1bcc -j 1")
        q_am1 = parse_sqm_mulliken_charges(sqm_out, n3)
        print(f"AM1 Mulliken sum(q)={sum(q_am1):.6f} e (min={min(q_am1):.4f}, max={max(q_am1):.4f})")
        dp3_am1_ac = os.path.join(WORK_DIR, "dp3_am1.ac")
        inject_charges_into_ac(bt_ac, dp3_am1_ac, q_am1)
        run_cmd(
            [AM1BCC, "-i", "dp3_am1.ac", "-o", "dp3_bcc.ac", "-f", "ac", "-p", BCCPARM, "-j", "1", "-s", "2"],
            cwd=WORK_DIR,
        )
        q3 = parse_ac_charges(dp3_bcc_ac)
    else:
        AllChem.EmbedMolecule(dp3_mol, AllChem.ETKDGv3())
        AllChem.MMFFOptimizeMolecule(dp3_mol, maxIters=500)
        dp3_sdf = os.path.join(WORK_DIR, "dp3.sdf")
        Chem.MolToMolFile(dp3_mol, dp3_sdf)
        run_cmd(
            [
                ANTECHAMBER,
                "-i", "dp3.sdf", "-fi", "sdf",
                "-o", "dp3_bcc.ac", "-fo", "ac",
                "-c", "bcc", "-at", "gaff2", "-j", "5",
                "-nc", "0", "-pf", "y",
            ],
            cwd=WORK_DIR,
        )
        q3 = parse_ac_charges(dp3_bcc_ac)
    assert len(q3) == n3, f"Expected {n3} charges, got {len(q3)}"
    print(f"DP=3 AM1-BCC total charge = {sum(q3):.6f} e (min={min(q3):.4f}, max={max(q3):.4f})")

    # Build DP=8 using the exact same generator to verify exact order match with ORIG_SDF
    dp8_mol, dp8_meta = build_oligomer_mol(PSMILES, dp=8)
    orig_suppl = Chem.SDMolSupplier(ORIG_SDF, removeHs=False)
    orig_dp8 = orig_suppl[0]
    assert orig_dp8.GetNumAtoms() == N_ATOMS_CHAIN == dp8_mol.GetNumAtoms()
    for i in range(N_ATOMS_CHAIN):
        assert orig_dp8.GetAtomWithIdx(i).GetSymbol() == dp8_mol.GetAtomWithIdx(i).GetSymbol(), (
            f"Atom {i} symbol mismatch between ORIG_SDF and build_oligomer_mol"
        )

    # Build direct lookup from DP=3 using exact (unit_idx, local_key, symbol)
    # head=0, middle=1, tail=2 (head/tail H-caps have unique local_keys on u=0 / u=2)
    q3_by_role = {}
    for i, m in enumerate(dp3_meta):
        key = (m["unit_idx"], m["local_key"], m["symbol"])
        assert key not in q3_by_role, f"Duplicate key in dp3_meta: {key}"
        q3_by_role[key] = q3[i]

    # Map onto DP=8 chain (u=0 -> head u=0, u=1..6 -> mid u=1, u=7 -> tail u=2)
    q8 = []
    for i, m in enumerate(dp8_meta):
        u_idx = m["unit_idx"]
        src_u = 0 if u_idx == 0 else (2 if u_idx == 7 else 1)
        key = (src_u, m["local_key"], m["symbol"])
        assert key in q3_by_role, f"Missing key when mapping dp8 atom {i}: {key}"
        q8.append(q3_by_role[key])

    assert len(q8) == N_ATOMS_CHAIN
    raw_net = sum(q8)
    # Distribute tiny neutrality residual evenly (report explicitly)
    drift_per_atom = raw_net / N_ATOMS_CHAIN
    q8_neut = [round(q - drift_per_atom, 6) for q in q8]
    # Force exact .6f string neutrality so 12 * sum(q8) == 0.000000 identically
    q8_neut[0] = round(q8_neut[0] - sum(q8_neut), 6)
    print(
        f"DP=8 mapped AM1-BCC: raw_net={raw_net:.6f} e, "
        f"neutrality_shift={drift_per_atom:+.6f} e/atom, final_net={sum(q8_neut):.2e} e"
    )
    info = {
        "dp3_n_atoms": n3,
        "dp3_net_q": round(sum(q3), 6),
        "dp8_raw_net_q": round(raw_net, 6),
        "dp8_shift_per_atom": round(drift_per_atom, 6),
        "dp8_final_net_q": float(sum(q8_neut)),
    }
    return q8_neut, info


def parse_pcff_data_atoms_and_box(data_path: str) -> tuple[dict[int, str], dict[int, float], list[tuple], list[str], str]:
    """Parse Masses labels, box bounds, and full atom list from PCFF data file."""
    with open(data_path, "r") as f:
        lines = f.readlines()

    type_to_label = {}
    type_to_mass = {}
    atoms = []
    box_lines = []
    in_masses = False
    in_atoms = False
    for line in lines:
        s = line.strip()
        if any(s.endswith(ax) for ax in ("xlo xhi", "ylo yhi", "zlo zhi")):
            box_lines.append(line)
        if s == "Masses":
            in_masses = True
            continue
        if in_masses:
            if s.startswith(("Pair", "Bond", "Angle", "Dihedral", "Improper", "Atoms")):
                in_masses = False
            elif s:
                m = re.match(r"(\d+)\s+([0-9.eE+-]+)\s*#?\s*(\S*)", s)
                if m:
                    tid = int(m.group(1))
                    type_to_mass[tid] = float(m.group(2))
                    type_to_label[tid] = m.group(3)
        if s.startswith("Atoms"):
            in_atoms = True
            continue
        if in_atoms:
            if s.startswith(("Velocities", "Bonds", "Angles", "Dihedrals", "Impropers")):
                in_atoms = False
            elif s:
                p = s.split()
                aid, mol, atype = int(p[0]), int(p[1]), int(p[2])
                q = float(p[3])
                x, y, z = float(p[4]), float(p[5]), float(p[6])
                atoms.append((aid, mol, atype, q, x, y, z, p[7:]))
    atoms.sort(key=lambda r: r[0])
    assert len(atoms) == N_ATOMS_TOTAL, f"Expected {N_ATOMS_TOTAL} atoms, got {len(atoms)}"
    return type_to_label, type_to_mass, atoms, box_lines, "".join(lines)


def build_group_b_pcff_bcc(q8: list[float], type_to_label: dict[int, str], type_to_mass: dict[int, float]) -> dict:
    """Create B_pcff_bcc LAMMPS data file keeping exact PCFF parameters, replacing only charges."""
    os.makedirs(os.path.join(B_DIR, "step1_topo"), exist_ok=True)
    os.makedirs(os.path.join(B_DIR, "stage4a_equil"), exist_ok=True)

    # Verify element order on chain 1 vs ORIG_SDF
    orig_dp8 = Chem.SDMolSupplier(ORIG_SDF, removeHs=False)[0]
    with open(ORIG_DATA, "r") as f:
        lines = f.readlines()

    out_lines = []
    in_atoms = False
    replaced = 0
    old_q_by_type = defaultdict(list)
    new_q_by_type = defaultdict(list)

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
                local_idx = (aid - 1) % N_ATOMS_CHAIN
                q_new = q8[local_idx]
                if aid <= N_ATOMS_CHAIN:
                    mass = type_to_mass[atype]
                    sym_sdf = orig_dp8.GetAtomWithIdx(local_idx).GetSymbol()
                    expected_mass = {"C": 12.01, "O": 16.00, "N": 14.01, "H": 1.008}[sym_sdf]
                    assert abs(mass - expected_mass) < 0.05, (
                        f"Element mismatch at atom {aid}: mass={mass}, sdf={sym_sdf}"
                    )
                old_q_by_type[type_to_label[atype]].append(q_old)
                new_q_by_type[type_to_label[atype]].append(q_new)
                tail = " ".join(p[7:])
                out_lines.append(
                    f"{aid:6d} {mol:4d} {atype:4d} {q_new:12.6f} {float(p[4]):14.8f} {float(p[5]):14.8f} {float(p[6]):14.8f} {tail}\n"
                )
                replaced += 1
                continue
        out_lines.append(line)

    assert replaced == N_ATOMS_TOTAL
    out_data = os.path.join(B_DIR, "step1_topo", "ANC_01_pcff_bcc.data")
    with open(out_data, "w") as f:
        f.writelines(out_lines)

    # Print charge comparison table by PCFF type
    print("\n=== Charge Comparison by PCFF Atom Type (#bond_increments vs AM1-BCC) ===")
    comp = {}
    for tname in sorted(old_q_by_type.keys()):
        mo = float(np.mean(old_q_by_type[tname]))
        mn = float(np.mean(new_q_by_type[tname]))
        comp[tname] = {"old_mean": round(mo, 4), "bcc_mean": round(mn, 4), "diff": round(mn - mo, 4)}
        print(f"  {tname:6s}: old={mo:+.4f}  |  AM1-BCC={mn:+.4f}  |  diff={mn - mo:+.4f}  (n={len(old_q_by_type[tname])})")

    # Write Stage 4A script (exact copy of ORIG_S4A_IN with updated paths)
    s4a_out = os.path.join(B_DIR, "stage4a_equil", "in.stage4a_pcff_bcc")
    with open(ORIG_S4A_IN, "r") as f:
        txt = f.read()
    txt = txt.replace(ORIG_DATA, out_data)
    txt = txt.replace(os.path.join(ORIG_DIR, "stage4a_equil"), os.path.join(B_DIR, "stage4a_equil"))
    with open(s4a_out, "w") as f:
        f.write(txt)

    return {"data_path": out_data, "in_script": s4a_out, "charge_comp": comp}


def build_group_c_gaff2_bcc(q8: list[float], pcff_atoms: list[tuple], box_lines: list[str]) -> dict:
    """Create C_gaff2_bcc LAMMPS data using ParmEd from GAFF2 prmtop + identical AM1-BCC charges & coords."""
    import parmed as pmd

    os.makedirs(os.path.join(C_DIR, "step1_topo"), exist_ok=True)
    os.makedirs(os.path.join(C_DIR, "stage4a_equil"), exist_ok=True)

    # 1. Atom-type DP=8 with GAFF2 (fast gasteiger dummy charges, then overwrite with AM1-BCC)
    dp8_sdf_local = os.path.join(WORK_DIR, "chain_dp8.sdf")
    if not os.path.exists(dp8_sdf_local):
        with open(ORIG_SDF, "rb") as src, open(dp8_sdf_local, "wb") as dst:
            dst.write(src.read())

    dp8_typed_mol2 = os.path.join(WORK_DIR, "chain_dp8_gaff2_raw.mol2")
    run_cmd(
        [
            ANTECHAMBER,
            "-i", "chain_dp8.sdf", "-fi", "sdf",
            "-o", "chain_dp8_gaff2_raw.mol2", "-fo", "mol2",
            "-at", "gaff2", "-j", "5", "-nc", "0", "-pf", "y",
        ],
        cwd=WORK_DIR,
    )
    # Verify antechamber preserved exact atom order & elements vs chain_dp8.sdf
    m2_names, _, m2_types = parse_mol2_charges(dp8_typed_mol2)
    orig_dp8_check = Chem.SDMolSupplier(ORIG_SDF, removeHs=False)[0]
    assert len(m2_names) == N_ATOMS_CHAIN
    for i in range(N_ATOMS_CHAIN):
        sym_sdf = orig_dp8_check.GetAtomWithIdx(i).GetSymbol().upper()
        sym_m2 = m2_names[i][0].upper()
        assert sym_sdf == sym_m2, f"Order mismatch at {i}: sdf={sym_sdf}, mol2={m2_names[i]}"
    dp8_bcc_mol2 = os.path.join(WORK_DIR, "chain_dp8_gaff2_bcc.mol2")
    write_mol2_with_charges(dp8_typed_mol2, dp8_bcc_mol2, q8)

    frcmod = os.path.join(WORK_DIR, "chain_dp8.frcmod")
    run_cmd([PARMCHK2, "-i", "chain_dp8_gaff2_bcc.mol2", "-f", "mol2", "-o", "chain_dp8.frcmod", "-s", "gaff2"], cwd=WORK_DIR)
    frc_txt = open(frcmod).read()
    attn_lines = [l for l in frc_txt.splitlines() if "ATTN" in l]
    print(f"GAFF2 frcmod generated: {len(attn_lines)} ATTN lines")
    for l in attn_lines[:10]:
        print("  ATTN:", l)

    # 2. Build single-chain AMBER prmtop/inpcrd via tleap
    tleap_in = os.path.join(WORK_DIR, "tleap_chain1.in")
    with open(tleap_in, "w") as f:
        f.write(
            "source leaprc.gaff2\n"
            f"loadamberparams {frcmod}\n"
            f"mol = loadmol2 {dp8_bcc_mol2}\n"
            "check mol\n"
            f"saveamberparm mol {WORK_DIR}/chain1.prmtop {WORK_DIR}/chain1.inpcrd\n"
            "quit\n"
        )
    run_cmd([TLEAP, "-f", "tleap_chain1.in"], cwd=WORK_DIR)

    # 3. Replicate single-chain prmtop x12 with ParmEd and assign exact coords/box from ANC_01_pcff_patched.data
    s1 = pmd.load_file(os.path.join(WORK_DIR, "chain1.prmtop"), os.path.join(WORK_DIR, "chain1.inpcrd"))
    assert len(s1.atoms) == N_ATOMS_CHAIN
    total_q_s1 = sum(a.charge for a in s1.atoms)
    print(f"GAFF2 single-chain prmtop: {len(s1.atoms)} atoms, sum(q)={total_q_s1:.2e} e")

    # Verify atom element order matches pcff chain 1
    elem_map = {1: "H", 6: "C", 7: "N", 8: "O"}
    box_s = "".join(box_lines)
    xlo, xhi = map(float, re.search(r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+xlo xhi", box_s).groups())
    ylo, yhi = map(float, re.search(r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+ylo yhi", box_s).groups())
    zlo, zhi = map(float, re.search(r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+zlo zhi", box_s).groups())
    Lx, Ly, Lz = xhi - xlo, yhi - ylo, zhi - zlo

    # Shift coordinates by (-xlo, -ylo, -zlo) so box starts at 0,0,0 cleanly
    coords = np.array([[a[4] - xlo, a[5] - ylo, a[6] - zlo] for a in pcff_atoms], dtype=float)
    # Write pure LAMMPS data file directly from ParmEd single-chain topology (amber->lammps exact)
    # First check bond/angle/dihedral/improper types cleanly
    at_types = sorted({a.type for a in s1.atoms})
    at_map = {t: i + 1 for i, t in enumerate(at_types)}
    at_mass = {a.type: a.mass for a in s1.atoms}
    at_lj = {}
    for a in s1.atoms:
        # ParmEd stores rmin_half (A) and epsilon (kcal/mol); LAMMPS lj/cut wants sigma = rmin_half * 2^(5/6)
        sigma = float(a.rmin) * (2.0 ** (5.0 / 6.0))
        eps = float(a.epsilon)
        at_lj[a.type] = (eps, sigma)

    bond_types_list = []
    bond_type_map = {}
    bonds_c1 = []
    for b in s1.bonds:
        bt = (round(float(b.type.k), 6), round(float(b.type.req), 6), f"{b.atom1.type}-{b.atom2.type}")
        key = (bt[0], bt[1])
        if key not in bond_type_map:
            bond_type_map[key] = len(bond_types_list) + 1
            bond_types_list.append(bt)
        bonds_c1.append((bond_type_map[key], b.atom1.idx + 1, b.atom2.idx + 1))

    angle_types_list = []
    angle_type_map = {}
    angles_c1 = []
    for ang in s1.angles:
        at = (round(float(ang.type.k), 6), round(float(ang.type.theteq), 6), f"{ang.atom1.type}-{ang.atom2.type}-{ang.atom3.type}")
        key = (at[0], at[1])
        if key not in angle_type_map:
            angle_type_map[key] = len(angle_types_list) + 1
            angle_types_list.append(at)
        angles_c1.append((angle_type_map[key], ang.atom1.idx + 1, ang.atom2.idx + 1, ang.atom3.idx + 1))

    # Dihedrals: group proper vs improper (ParmEd stores improper with improper=True)
    # Use LAMMPS dihedral_style fourier for exact multi-term AMBER/GAFF2 support!
    dih_groups_proper = defaultdict(list)
    dih_groups_improper = defaultdict(list)
    for d in s1.dihedrals:
        idxs = (d.atom1.idx + 1, d.atom2.idx + 1, d.atom3.idx + 1, d.atom4.idx + 1)
        term = (round(float(d.type.phi_k), 6), int(round(d.type.per)), round(float(d.type.phase), 4))
        if d.improper:
            dih_groups_improper[idxs].append(term)
        else:
            dih_groups_proper[idxs].append(term)

    prop_types_list = []
    prop_type_map = {}
    props_c1 = []
    for idxs, terms in sorted(dih_groups_proper.items()):
        key = tuple(sorted(terms))
        if key not in prop_type_map:
            prop_type_map[key] = len(prop_types_list) + 1
            prop_types_list.append(key)
        props_c1.append((prop_type_map[key], *idxs))

    # Impropers in LAMMPS improper_style cvff: K d n where d = +1 (phase=0) or -1 (phase=180)
    imp_types_list = []
    imp_type_map = {}
    imps_c1 = []
    for idxs, terms in sorted(dih_groups_improper.items()):
        for phi_k, per, phase in terms:
            if abs(phi_k) < 1e-10:
                continue
            d_sign = -1 if abs(phase - 180.0) < 1.0 else 1
            key = (phi_k, d_sign, per)
            if key not in imp_type_map:
                imp_type_map[key] = len(imp_types_list) + 1
                imp_types_list.append(key)
            # In AMBER prmtop, the 3rd atom (idxs[2]) is the central atom; LAMMPS cvff expects central atom FIRST
            a1, a2, a3_center, a4 = idxs
            imps_c1.append((imp_type_map[key], a3_center, a1, a2, a4))

    out_data = os.path.join(C_DIR, "step1_topo", "ANC_01_gaff2_bcc.data")
    with open(out_data, "w") as f:
        f.write("LAMMPS data file for ANC_01 (GAFF2 + AM1-BCC, 12x DP=8, exact coords)\n\n")
        f.write(f"{N_ATOMS_TOTAL:8d} atoms\n")
        f.write(f"{len(bonds_c1) * N_CHAINS:8d} bonds\n")
        f.write(f"{len(angles_c1) * N_CHAINS:8d} angles\n")
        f.write(f"{len(props_c1) * N_CHAINS:8d} dihedrals\n")
        f.write(f"{len(imps_c1) * N_CHAINS:8d} impropers\n\n")
        f.write(f"{len(at_types):8d} atom types\n")
        f.write(f"{len(bond_types_list):8d} bond types\n")
        f.write(f"{len(angle_types_list):8d} angle types\n")
        f.write(f"{len(prop_types_list):8d} dihedral types\n")
        f.write(f"{len(imp_types_list):8d} improper types\n\n")
        f.write("".join(box_lines) + "\n")

        f.write("Masses\n\n")
        for t in at_types:
            f.write(f"{at_map[t]:4d} {at_mass[t]:10.6f} # {t}\n")

        f.write("\nPair Coeffs # lj/cut/coul/long\n\n")
        for t in at_types:
            eps, sig = at_lj[t]
            f.write(f"{at_map[t]:4d} {eps:12.6f} {sig:12.6f} # {t}\n")

        f.write("\nBond Coeffs # harmonic\n\n")
        for i, (k, req, lbl) in enumerate(bond_types_list, 1):
            f.write(f"{i:4d} {k:12.6f} {req:12.6f} # {lbl}\n")

        f.write("\nAngle Coeffs # harmonic\n\n")
        for i, (k, th, lbl) in enumerate(angle_types_list, 1):
            f.write(f"{i:4d} {k:12.6f} {th:12.6f} # {lbl}\n")

        f.write("\nDihedral Coeffs # fourier\n\n")
        for i, terms in enumerate(prop_types_list, 1):
            parts = [f"{len(terms)}"]
            for phi_k, per, phase in terms:
                parts.append(f"{phi_k:.6f} {per:d} {phase:.4f}")
            f.write(f"{i:4d} " + " ".join(parts) + "\n")

        f.write("\nImproper Coeffs # cvff\n\n")
        for i, (k, d_sign, per) in enumerate(imp_types_list, 1):
            f.write(f"{i:4d} {k:12.6f} {d_sign:3d} {per:3d}\n")

        f.write("\nAtoms # full\n\n")
        for c in range(N_CHAINS):
            offset = c * N_ATOMS_CHAIN
            for a in s1.atoms:
                aid = offset + a.idx + 1
                _, _, _, _, x, y, z, img_flags = pcff_atoms[aid - 1]
                tail = " ".join(img_flags)
                f.write(f"{aid:6d} {c+1:4d} {at_map[a.type]:4d} {q8[a.idx]:12.6f} {x:14.8f} {y:14.8f} {z:14.8f} {tail}\n")

        f.write("\nBonds\n\n")
        bid = 1
        for c in range(N_CHAINS):
            off = c * N_ATOMS_CHAIN
            for bt, i1, i2 in bonds_c1:
                f.write(f"{bid:6d} {bt:4d} {i1+off:6d} {i2+off:6d}\n")
                bid += 1

        f.write("\nAngles\n\n")
        angid = 1
        for c in range(N_CHAINS):
            off = c * N_ATOMS_CHAIN
            for at, i1, i2, i3 in angles_c1:
                f.write(f"{angid:6d} {at:4d} {i1+off:6d} {i2+off:6d} {i3+off:6d}\n")
                angid += 1

        f.write("\nDihedrals\n\n")
        did = 1
        for c in range(N_CHAINS):
            off = c * N_ATOMS_CHAIN
            for dt, i1, i2, i3, i4 in props_c1:
                f.write(f"{did:6d} {dt:4d} {i1+off:6d} {i2+off:6d} {i3+off:6d} {i4+off:6d}\n")
                did += 1

        f.write("\nImpropers\n\n")
        iid = 1
        for c in range(N_CHAINS):
            off = c * N_ATOMS_CHAIN
            for it, i1, i2, i3, i4 in imps_c1:
                f.write(f"{iid:6d} {it:4d} {i1+off:6d} {i2+off:6d} {i3+off:6d} {i4+off:6d}\n")
                iid += 1

    # Write Stage 4A script for GAFF2 (identical T/P/time schedule to PCFF!)
    with open(ORIG_S4A_IN, "r") as f:
        txt = f.read()
    # Replace style header block
    gaff_header = (
        "# Stage 4a — GAFF2 + AM1-BCC (identical schedule to PCFF ANC_01)\n"
        "units real\n"
        "atom_style full\n"
        "boundary p p p\n"
        "pair_style lj/cut/coul/long 10.0\n"
        "pair_modify mix arithmetic tail yes\n"
        "bond_style harmonic\n"
        "angle_style harmonic\n"
        "dihedral_style fourier\n"
        "improper_style cvff\n"
        "special_bonds lj 0.0 0.0 0.5 coul 0.0 0.0 0.8333333333\n"
    )
    txt = re.sub(r"# Stage 4a.*?special_bonds[^\n]*\n", gaff_header, txt, flags=re.S)
    txt = txt.replace(ORIG_DATA, out_data)
    txt = txt.replace(os.path.join(ORIG_DIR, "stage4a_equil"), os.path.join(C_DIR, "stage4a_equil"))
    s4a_out = os.path.join(C_DIR, "stage4a_equil", "in.stage4a_gaff2_bcc")
    with open(s4a_out, "w") as f:
        f.write(txt)

    return {
        "data_path": out_data,
        "in_script": s4a_out,
        "n_atom_types": len(at_types),
        "n_bond_types": len(bond_types_list),
        "n_angle_types": len(angle_types_list),
        "n_dihedral_types": len(prop_types_list),
        "n_improper_types": len(imp_types_list),
        "frcmod_attn_lines": len(attn_lines),
        "chain1_net_q": float(total_q_s1),
    }


def main() -> None:
    os.makedirs(OUT_ROOT, exist_ok=True)
    q8, q_info = build_trimer_bcc_charges()
    type_to_label, type_to_mass, pcff_atoms, box_lines, _ = parse_pcff_data_atoms_and_box(ORIG_DATA)
    res_b = build_group_b_pcff_bcc(q8, type_to_label, type_to_mass)
    res_c = build_group_c_gaff2_bcc(q8, pcff_atoms, box_lines)

    summary = {
        "charge_info": q_info,
        "group_b_pcff_bcc": res_b,
        "group_c_gaff2_bcc": res_c,
        "sha256": {
            "orig_data": sha256_file(ORIG_DATA),
            "b_data": sha256_file(res_b["data_path"]),
            "c_data": sha256_file(res_c["data_path"]),
        },
    }
    meta_out = os.path.join(OUT_ROOT, "prep_audit.json")
    with open(meta_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== ALL PREPARED CLEANLY -> {meta_out} ===")
    print(json.dumps(summary["sha256"], indent=2))


if __name__ == "__main__":
    main()
