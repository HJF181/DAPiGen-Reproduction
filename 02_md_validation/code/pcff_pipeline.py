#!/usr/bin/env python3
"""General Automated PCFF (Class II) MD Pipeline for Polyimides (Phase 1–5).

Capabilities:
  1. PSMILES -> DP-mer oligomer chain (RDKit ETKDGv3 / trimer-propagation + MMFF94s)
  2. General RDKit-SMARTS -> PCFF atom typer covering all major PI functional groups
  3. Dynamic official `pcff.frc` #bond_increments charge engine (exact neutrality)
  4. PACKMOL low-density amorphous box -> .car/.mdf -> msi2lmp (-class II -frc pcff)
  5. Signature-based PCFF auto-patcher + strict zero-parameter audit + 0-step GPU LAMMPS check
  6. Stage 4a: 900 K melt + compact cyclic compression-decompression (10000->5000->1000->1 atm)
               + 300 K NPT production -> rho, FFV (Bondi + grid probe), exact CED, R_3D_rod, dihedrals
  7. Stage 4b: 950 K melt + stepwise NPT cooling (950 K -> 250 K, dT=25 K) -> bilinear MD-Tg & CLTE_MD_iso
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Environment paths on Ubuntu workstation (md-ubuntu-ts)
# ---------------------------------------------------------------------------
HJF_MDL_BIN = "/home/hanyi/miniconda3/envs/hjf_mdl/bin"
MPIRUN_BIN = "/usr/bin/mpirun"
LMP_GPU_BIN = "/home/hanyi/HJF/lammps_rtx2070/build/lmp"
MSI2LMP_BIN = "/home/hanyi/.local/bin/msi2lmp"
PACKMOL_BIN = f"{HJF_MDL_BIN}/packmol"
PCFF_FRC_PATH = "/home/hanyi/HJF/lammps_rtx2070/lammps-stable_29Aug2024_update1/tools/msi2lmp/frc_files/pcff.frc"

# Bondi van der Waals radii (Angstrom) for FFV calculation
BONDI_RADII = {
    1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98,
}

# ---------------------------------------------------------------------------
# Utility: command runner
# ---------------------------------------------------------------------------
def run_cmd(
    cmd: list[str],
    cwd: str,
    stdin_path: str | None = None,
    log_path: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PATH"] = f"/usr/bin:{HJF_MDL_BIN}:{os.path.dirname(MSI2LMP_BIN)}:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["MSI2LMP_LIBRARY"] = os.path.dirname(PCFF_FRC_PATH)
    if stdin_path is not None:
        with open(stdin_path, "r", encoding="utf-8") as fin:
            proc = subprocess.run(cmd, stdin=fin, cwd=cwd, env=env, capture_output=True, text=True)
    else:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if log_path is not None:
        with open(log_path, "w", encoding="utf-8") as flog:
            flog.write(proc.stdout)
            if proc.stderr:
                flog.write("\n--- STDERR ---\n")
                flog.write(proc.stderr)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT tail:\n{proc.stdout[-1500:]}\nSTDERR tail:\n{proc.stderr[-1500:]}"
        )
    return proc


# ---------------------------------------------------------------------------
# 1. Polymer Chain Builder (PSMILES -> DP-mer 3D oligomer)
# ---------------------------------------------------------------------------
def stitch_polymer_chain(repeat_smiles: str, dp: int) -> tuple[Chem.Mol, list[dict[str, Any]]]:
    """Stitch `dp` repeat units head-to-tail and H-cap both chain ends cleanly."""
    unit = Chem.MolFromSmiles(repeat_smiles)
    if unit is None:
        raise ValueError(f"Invalid PSMILES: {repeat_smiles}")
    Chem.Kekulize(unit, clearAromaticFlags=True)

    stars = [a.GetIdx() for a in unit.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2:
        raise ValueError(f"Expected 2 '*' attachment points, got {len(stars)} in {repeat_smiles}")

    star_head, star_tail = None, None
    for s in stars:
        nbrs = list(unit.GetAtomWithIdx(s).GetNeighbors())
        if len(nbrs) != 1:
            raise ValueError("Attachment point '*' must be monovalent.")
        if nbrs[0].GetAtomicNum() == 7:
            star_tail = s
        else:
            star_head = s
    if star_head is None or star_tail is None:
        star_head, star_tail = stars[0], stars[1]

    nbr_head_orig = unit.GetAtomWithIdx(star_head).GetNeighbors()[0].GetIdx()
    nbr_tail_orig = unit.GetAtomWithIdx(star_tail).GetNeighbors()[0].GetIdx()

    rw_u = Chem.RWMol(unit)
    for s in sorted([star_head, star_tail], reverse=True):
        rw_u.RemoveAtom(s)

    def remap(orig_idx: int) -> int:
        return orig_idx - sum(1 for s in (star_head, star_tail) if s < orig_idx)

    head_attach = remap(nbr_head_orig)
    tail_attach = remap(nbr_tail_orig)
    core_unit = rw_u.GetMol()
    n_core = core_unit.GetNumAtoms()

    comb = Chem.RWMol()
    for u in range(dp):
        offset = u * n_core
        for local_i in range(n_core):
            a_src = core_unit.GetAtomWithIdx(local_i)
            a_new = Chem.Atom(a_src.GetAtomicNum())
            a_new.SetFormalCharge(a_src.GetFormalCharge())
            a_new.SetIsAromatic(a_src.GetIsAromatic())
            a_new.SetIntProp("unit_idx", u)
            a_new.SetIntProp("local_heavy_idx", local_i)
            comb.AddAtom(a_new)
        for b in core_unit.GetBonds():
            comb.AddBond(offset + b.GetBeginAtomIdx(), offset + b.GetEndAtomIdx(), b.GetBondType())
        if u > 0:
            comb.AddBond((u - 1) * n_core + tail_attach, u * n_core + head_attach, Chem.BondType.SINGLE)

    for end_idx in (head_attach, (dp - 1) * n_core + tail_attach):
        a = comb.GetAtomWithIdx(end_idx)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)

    heavy_mol = comb.GetMol()
    Chem.SanitizeMol(heavy_mol)
    mol_h = Chem.AddHs(heavy_mol)

    parent_h_cnt: dict[tuple[int, int], int] = {}
    atom_meta: list[dict[str, Any]] = []
    for idx in range(mol_h.GetNumAtoms()):
        a = mol_h.GetAtomWithIdx(idx)
        if a.GetAtomicNum() == 1:
            p = a.GetNeighbors()[0]
            u = p.GetIntProp("unit_idx")
            li = p.GetIntProp("local_heavy_idx")
            rk = parent_h_cnt.get((u, li), 0)
            parent_h_cnt[(u, li)] = rk + 1
            local_key = f"H_{li}_{rk}"
        else:
            u = a.GetIntProp("unit_idx")
            li = a.GetIntProp("local_heavy_idx")
            local_key = f"A_{li}"
        atom_meta.append({
            "atom_idx": idx,
            "atomic_num": int(a.GetAtomicNum()),
            "symbol": a.GetSymbol(),
            "unit_idx": int(u),
            "local_heavy_idx": int(li),
            "local_key": local_key,
            "is_head_attach": (a.GetAtomicNum() > 1 and u == 0 and li == head_attach),
            "is_tail_attach": (a.GetAtomicNum() > 1 and u == dp - 1 and li == tail_attach),
        })
    return mol_h, atom_meta


def _rodrigues_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = axis / max(1e-12, float(np.linalg.norm(axis)))
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3) * c + s * K + (1.0 - c) * np.outer(u, u)


def _align_vector_rot(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / max(1e-12, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-12, float(np.linalg.norm(v_to)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        return _rodrigues_rot(np.cross(a, ortho), np.pi)
    return _rodrigues_rot(np.cross(a, b), float(np.arccos(dot)))


def embed_and_optimize_3d(mol: Chem.Mol, seed: int = 2026) -> Chem.Mol:
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = True
    params.maxIterations = 2500
    params.numThreads = 0
    res = AllChem.EmbedMolecule(mol, params)
    if res != 0:
        res = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)
        if res != 0:
            raise RuntimeError("RDKit 3D embedding failed.")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=600)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=600)
    _align_principal_axis(mol)
    return mol


def _align_principal_axis(mol: Chem.Mol) -> None:
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float64)
    centered = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    aligned = centered @ vt.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, aligned[i].tolist())


def build_chain_3d_from_trimer(
    trimer_mol: Chem.Mol,
    trimer_meta: list[dict[str, Any]],
    chain_mol: Chem.Mol,
    chain_meta: list[dict[str, Any]],
    dp: int,
    seed: int = 2027,
) -> Chem.Mol:
    tconf = trimer_mol.GetConformer()
    tcoords = np.array([list(tconf.GetAtomPosition(i)) for i in range(trimer_mol.GetNumAtoms())], dtype=np.float64)
    tail_key, head_key = None, None
    for b in trimer_mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ui, uj = trimer_meta[i]["unit_idx"], trimer_meta[j]["unit_idx"]
        if (ui, uj) == (1, 2):
            tail_key, head_key = trimer_meta[i]["local_key"], trimer_meta[j]["local_key"]
            break
        if (ui, uj) == (2, 1):
            tail_key, head_key = trimer_meta[j]["local_key"], trimer_meta[i]["local_key"]
            break
    if tail_key is None or head_key is None:
        raise RuntimeError("Inter-unit bond not found in trimer.")

    u0_tpl = {m["local_key"]: tcoords[m["atom_idx"]].copy() for m in trimer_meta if m["unit_idx"] == 0}
    u1_tpl = {m["local_key"]: tcoords[m["atom_idx"]].copy() for m in trimer_meta if m["unit_idx"] == 1}
    u2_tpl = {m["local_key"]: tcoords[m["atom_idx"]].copy() for m in trimer_meta if m["unit_idx"] == 2}

    v_in_u1 = u1_tpl[head_key] - u0_tpl[tail_key]
    v_out_u1 = u2_tpl[head_key] - u1_tpl[tail_key]
    bond_len = float(np.linalg.norm(v_out_u1))
    v_in_u1_hat = v_in_u1 / max(1e-12, float(np.linalg.norm(v_in_u1)))
    v_out_u1_hat = v_out_u1 / max(1e-12, bond_len)
    v_in_u2_hat = v_out_u1_hat.copy()

    # Identify heavy-atom local keys & bond neighbors of head_key in unit template to avoid false 1-2/1-3 clash hits
    u1_heavy_keys = [
        m["local_key"] for m in trimer_meta
        if m["unit_idx"] == 1 and trimer_mol.GetAtomWithIdx(m["atom_idx"]).GetAtomicNum() > 1
    ]
    u2_heavy_keys = [
        m["local_key"] for m in trimer_meta
        if m["unit_idx"] == 2 and trimer_mol.GetAtomWithIdx(m["atom_idx"]).GetAtomicNum() > 1
    ]
    # Heavy atoms in u1 directly bonded to head_key (1-3 to prev_tail_pos)
    u1_idx_to_key = {m["atom_idx"]: m["local_key"] for m in trimer_meta if m["unit_idx"] == 1}
    u1_head_idx = next(m["atom_idx"] for m in trimer_meta if m["unit_idx"] == 1 and m["local_key"] == head_key)
    head_excl_keys = {head_key}
    for nb in trimer_mol.GetAtomWithIdx(u1_head_idx).GetNeighbors():
        if nb.GetIdx() in u1_idx_to_key:
            head_excl_keys.add(u1_idx_to_key[nb.GetIdx()])

    rng = np.random.default_rng(seed)
    placed = [{k: v.copy() for k, v in u0_tpl.items()}, {k: v.copy() for k, v in u1_tpl.items()}]
    curr_out_hat = v_out_u1_hat.copy()

    for u in range(2, dp):
        prev_tail_pos = placed[u - 1][tail_key]
        target_head_pos = prev_tail_pos + curr_out_hat * bond_len
        tpl = u2_tpl if u == dp - 1 else u1_tpl
        tpl_in_hat = v_in_u2_hat if u == dp - 1 else v_in_u1_hat
        cand_hkeys = [k for k in (u2_heavy_keys if u == dp - 1 else u1_heavy_keys) if k not in head_excl_keys]
        R_align = _align_vector_rot(tpl_in_hat, curr_out_hat)
        tpl_head = tpl[head_key]

        # Pre-collect previously placed heavy-atom coordinates (excluding prev_tail_pos to avoid 1-2/1-3 check)
        prev_pts_list = []
        for pu_idx, pu in enumerate(placed):
            pkeys = [
                m["local_key"] for m in trimer_meta
                if m["unit_idx"] == (0 if pu_idx == 0 else 1)
                and trimer_mol.GetAtomWithIdx(m["atom_idx"]).GetAtomicNum() > 1
            ]
            for pk in pkeys:
                if pu_idx == u - 1 and pk == tail_key:
                    continue
                if pk in pu:
                    prev_pts_list.append(pu[pk])
        prev_arr = np.array(prev_pts_list, dtype=np.float64) if prev_pts_list else np.zeros((0, 3))
        cand_rel = np.array([tpl[k] - tpl_head for k in cand_hkeys], dtype=np.float64)

        # Scan 36 candidate twist angles (every 10 deg) and pick clash-free orientation
        base_deg = float(rng.uniform(-180.0, 180.0))
        best_R_tot = None
        best_score = -1e9
        for k_ang in range(36):
            deg = base_deg + k_ang * 10.0
            R_twist = _rodrigues_rot(curr_out_hat, np.deg2rad(deg))
            R_tot = R_twist @ R_align
            if len(prev_arr) > 0 and len(cand_rel) > 0:
                c_pos = cand_rel @ R_tot.T + target_head_pos
                diff = c_pos[:, None, :] - prev_arr[None, :, :]
                min_d = float(np.sqrt(np.min(np.sum(diff * diff, axis=2))))
            else:
                min_d = 10.0
            # Score: strongly prioritize clash-free (min_d >= 2.4 A), then prefer larger clearance
            score = min(min_d, 3.5) + 0.05 * min_d
            if score > best_score:
                best_score = score
                best_R_tot = R_tot

        R_tot = best_R_tot
        pts = {k: ((v - tpl_head) @ R_tot.T + target_head_pos) for k, v in tpl.items()}
        placed.append(pts)
        if u < dp - 1:
            curr_out_hat = v_out_u1_hat @ R_tot.T
            curr_out_hat = curr_out_hat / max(1e-12, float(np.linalg.norm(curr_out_hat)))

    conf = Chem.Conformer(chain_mol.GetNumAtoms())
    for m in chain_meta:
        conf.SetAtomPosition(m["atom_idx"], placed[m["unit_idx"]][m["local_key"]].tolist())
    chain_mol.RemoveAllConformers()
    chain_mol.AddConformer(conf, assignId=True)
    if AllChem.MMFFHasAllMoleculeParams(chain_mol):
        AllChem.MMFFOptimizeMolecule(chain_mol, mmffVariant="MMFF94s", maxIters=800)
    else:
        AllChem.UFFOptimizeMolecule(chain_mol, maxIters=800)
    _align_principal_axis(chain_mol)
    return chain_mol


def _max_bond_len_A(mol: Chem.Mol) -> float:
    conf = mol.GetConformer()
    mx = 0.0
    for b in mol.GetBonds():
        p1 = conf.GetAtomPosition(b.GetBeginAtomIdx())
        p2 = conf.GetAtomPosition(b.GetEndAtomIdx())
        d = float(np.linalg.norm([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z]))
        if d > mx:
            mx = d
    return mx


def build_oligomer_3d(psmiles: str, dp: int = 8, seed: int = 2026) -> tuple[Chem.Mol, list[dict[str, Any]]]:
    for attempt in range(6):
        s_try = seed + attempt * 37
        chain_mol, chain_meta = stitch_polymer_chain(psmiles, dp=dp)
        if dp >= 4 and chain_mol.GetNumAtoms() > 300:
            tri_mol, tri_meta = stitch_polymer_chain(psmiles, dp=3)
            tri_mol = embed_and_optimize_3d(tri_mol, seed=s_try)
            chain_mol = build_chain_3d_from_trimer(tri_mol, tri_meta, chain_mol, chain_meta, dp=dp, seed=s_try + 1)
        else:
            chain_mol = embed_and_optimize_3d(chain_mol, seed=s_try)
        if _max_bond_len_A(chain_mol) < 2.05:
            return chain_mol, chain_meta
    # Return last attempt if all exceeded 2.05 A (will be caught by LAMMPS minimization audit)
    return chain_mol, chain_meta


# ---------------------------------------------------------------------------
# 2. General PCFF Atom Typer + Dynamic pcff.frc Bond-Increment Charge Engine
# ---------------------------------------------------------------------------
def load_pcff_frc_tables(frc_path: str = PCFF_FRC_PATH) -> dict[str, Any]:
    """Parse #atom_types, #equivalence, #auto_equivalence, and #bond_increments from pcff.frc."""
    atom_types: set[str] = set()
    equiv_bond: dict[str, str] = {}
    equiv_nonb: dict[str, str] = {}
    auto_equiv_bond: dict[str, str] = {}
    bond_inc: dict[tuple[str, str], tuple[float, float]] = {}

    sec = None
    with open(frc_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("!", ">", "@")):
                continue
            if s.startswith("#"):
                sec = s.split()[0]
                continue
            parts = s.split()
            if sec == "#atom_types" and len(parts) >= 5:
                atom_types.add(parts[2])
            elif sec == "#equivalence" and len(parts) >= 8:
                # Ver Ref Type NonB Bond Angle Torsion OOP
                t = parts[2]
                equiv_nonb[t] = parts[3]
                equiv_bond[t] = parts[4]
            elif sec == "#auto_equivalence" and len(parts) >= 5:
                t = parts[2]
                auto_equiv_bond[t] = parts[4]
            elif sec == "#bond_increments" and len(parts) >= 6:
                # Ver Ref I J DeltaIJ DeltaJI
                ti, tj = parts[2], parts[3]
                try:
                    dij, dji = float(parts[4]), float(parts[5])
                except ValueError:
                    continue
                bond_inc[(ti, tj)] = (dij, dji)
                bond_inc[(tj, ti)] = (dji, dij)

    return {
        "atom_types": atom_types,
        "equiv_bond": equiv_bond,
        "equiv_nonb": equiv_nonb,
        "auto_equiv_bond": auto_equiv_bond,
        "bond_inc": bond_inc,
    }


def _is_carbonyl_c(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    for b in atom.GetBonds():
        nbr = b.GetOtherAtom(atom)
        if nbr.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE:
            return True
    return False


def assign_pcff_types(mol: Chem.Mol) -> list[str]:
    """Assign native PCFF atom types to every atom (including explicit Hs) in an RDKit molecule."""
    types: list[str] = [""] * mol.GetNumAtoms()

    # Pass 1: Heavy atoms
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        if z == 1:
            continue
        nbrs = list(a.GetNeighbors())
        nbr_zs = [n.GetAtomicNum() for n in nbrs]
        hyb = a.GetHybridization()

        if z == 6:  # Carbon
            if _is_carbonyl_c(a):
                # Imide / amide / ester / acid carbonyl C -> c_1; ketone/aldehyde -> c_0
                other_heavies = [
                    n for b in a.GetBonds()
                    for n in [b.GetOtherAtom(a)]
                    if not (n.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE)
                ]
                if any(n.GetAtomicNum() in (7, 8) for n in other_heavies):
                    types[idx] = "c_1"
                else:
                    types[idx] = "c_0"
            elif a.GetIsAromatic():
                types[idx] = "cp"
            elif hyb == Chem.HybridizationType.SP:
                types[idx] = "ct"
            elif hyb == Chem.HybridizationType.SP2:
                types[idx] = "c="
            else:
                # sp3 carbon: use `c` for generic/quaternary/CF3, `c1`/`c2`/`c3` for CH/CH2/CH3
                # Note: c1, c2, c3, c4h, c4m all map to `c` in #equivalence, and `c` has broadest #bond_increments!
                # Using `c` for sp3 carbon guarantees clean #bond_increments with c_1, f, cp, n_2, o, sf!
                n_h = sum(1 for n in nbrs if n.GetAtomicNum() == 1)
                if any(n.GetAtomicNum() == 9 for n in nbrs):
                    types[idx] = "c"
                elif n_h == 3:
                    types[idx] = "c3"
                elif n_h == 2:
                    types[idx] = "c2"
                elif n_h == 1:
                    types[idx] = "c1"
                else:
                    types[idx] = "c"

        elif z == 7:  # Nitrogen
            n_carb = sum(1 for n in nbrs if _is_carbonyl_c(n))
            n_h = sum(1 for n in nbrs if n.GetAtomicNum() == 1)
            if n_carb >= 2 and n_h == 0:
                types[idx] = "n_2"  # Cyclic tertiary imide N
            elif n_carb >= 1:
                types[idx] = "n"    # Amide N (-C(=O)-NH-) or H-capped terminal imide NH
            elif a.GetIsAromatic():
                if a.GetDegree() == 2:
                    types[idx] = "np"  # Pyridine / benzoxazole / oxazole sp2 ring N
                else:
                    types[idx] = "nh"  # Benzimidazole / pyrrole aromatic NH / N-R
            elif hyb == Chem.HybridizationType.SP:
                types[idx] = "nt"
            elif any(n.GetIsAromatic() for n in nbrs):
                types[idx] = "nb"
            else:
                types[idx] = "na"

        elif z == 8:  # Oxygen
            # Double-bonded O
            dbl_nbrs = [b.GetOtherAtom(a) for b in a.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE]
            if dbl_nbrs:
                dz = dbl_nbrs[0].GetAtomicNum()
                if dz == 6:
                    types[idx] = "o_1"  # Carbonyl =O
                elif dz in (16, 15, 7):
                    types[idx] = "o="   # Sulfone / sulfoxide / phosphine oxide =O
                else:
                    types[idx] = "o="
            elif a.GetIsAromatic():
                types[idx] = "op"       # 5-membered aromatic ring O (benzoxazole, furan)
            elif any(n.GetAtomicNum() == 1 for n in nbrs):
                types[idx] = "oh"       # Hydroxyl -OH
            elif any(_is_carbonyl_c(n) for n in nbrs):
                types[idx] = "o_2"      # Ester single-bonded -O-
            elif any(n.GetAtomicNum() == 14 for n in nbrs):
                types[idx] = "osi"      # Siloxane O
            else:
                types[idx] = "o"        # Aromatic or aliphatic ether -O-

        elif z == 16:  # Sulfur
            dbl_o = sum(
                1 for b in a.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() == 8
            )
            if dbl_o >= 1:
                types[idx] = "sf"       # Sulfone / sulfonate S (equiv -> s')
            elif a.GetIsAromatic():
                types[idx] = "sp"       # Thiophene S
            else:
                types[idx] = "s"        # Thioether S

        elif z == 9:
            types[idx] = "f"
        elif z == 17:
            types[idx] = "cl"
        elif z == 35:
            types[idx] = "br"
        elif z == 53:
            types[idx] = "i"
        elif z == 14:
            types[idx] = "sio" if any(n.GetAtomicNum() == 8 for n in nbrs) else "si"
        elif z == 15:
            types[idx] = "p"
        else:
            raise ValueError(f"Unsupported element Z={z} ({a.GetSymbol()}) for PCFF typing.")

    # Pass 2: Hydrogens
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 1:
            continue
        p = a.GetNeighbors()[0]
        pt = types[p.GetIdx()]
        pz = p.GetAtomicNum()
        if pz == 7:
            types[a.GetIdx()] = "hn"
        elif pz == 8:
            types[a.GetIdx()] = "ho"
        elif pz == 16:
            types[a.GetIdx()] = "hs"
        elif pz == 14:
            types[a.GetIdx()] = "hsi"
        else:
            types[a.GetIdx()] = "h"

    return types


# Verified chemical fallback bond increments only for pairs absent from pcff.frc #bond_increments
EXTRA_BOND_INC: dict[tuple[str, str], tuple[float, float]] = {
    ("c_1", "n_2"): (0.1110, -0.1110),
    ("cp",  "n_2"): (0.2370, -0.2370),
    ("c",   "n_2"): (0.2000, -0.2000),  # Aliphatic C - imide N (e.g. 1,4-CHDA)
    ("c_1", "c"):   (0.0000,  0.0000),  # Alicyclic dianhydride C - imide C=O (CBDA, H-BPDA)
    ("c",   "sf"):  (0.0500, -0.0500),
    ("cp",  "sf"):  (0.0732, -0.0732),  # Same as cp-s' in pcff.frc
    ("o=",  "sf"):  (-0.1143, 0.1143),  # Same as o=-s' in pcff.frc
}


def compute_pcff_charges(
    mol: Chem.Mol,
    pcff_types: list[str],
    frc: dict[str, Any],
) -> tuple[list[float], list[str]]:
    """Compute exact zero-net-charge PCFF charges from official #bond_increments."""
    bond_inc = frc["bond_inc"]
    eq_b = frc["equiv_bond"]
    aeq_b = frc["auto_equiv_bond"]
    qs = [0.0] * mol.GetNumAtoms()
    fallbacks: list[str] = []

    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ti, tj = pcff_types[i], pcff_types[j]
        if ti == tj:
            continue
        pair = (ti, tj)
        if pair in bond_inc:
            di, dj = bond_inc[pair]
        elif pair in EXTRA_BOND_INC:
            di, dj = EXTRA_BOND_INC[pair]
        elif (tj, ti) in EXTRA_BOND_INC:
            dj, di = EXTRA_BOND_INC[(tj, ti)]
        else:
            # Try #equivalence bond mapping (e.g. c1/c2/c3 -> c, sf -> s', o= -> o-)
            ei, ej = eq_b.get(ti, ti), eq_b.get(tj, tj)
            if (ei, ej) in bond_inc:
                di, dj = bond_inc[(ei, ej)]
            elif (ei, ej) in EXTRA_BOND_INC:
                di, dj = EXTRA_BOND_INC[(ei, ej)]
            elif (ej, ei) in EXTRA_BOND_INC:
                dj, di = EXTRA_BOND_INC[(ej, ei)]
            else:
                ai, aj = aeq_b.get(ti, ei), aeq_b.get(tj, ej)
                if (ai, aj) in bond_inc:
                    di, dj = bond_inc[(ai, aj)]
                else:
                    di, dj = 0.0, 0.0
                    fallbacks.append(f"{ti}-{tj} (eq {ei}-{ej}) -> 0.0")
        qs[i] += di
        qs[j] += dj

    # Enforce strict floating-point zero net charge (already ~1e-16 by antisymmetry)
    net = sum(qs)
    if abs(net) > 1e-6:
        raise RuntimeError(f"PCFF bond-increment charge neutrality violated: net={net}")
    mean_q = net / len(qs)
    qs = [q - mean_q for q in qs]
    return qs, sorted(set(fallbacks))


# ---------------------------------------------------------------------------
# 3. Signature-Based PCFF Auto-Patcher (Generalizes Novel_PI_2_PCFF Patches)
# ---------------------------------------------------------------------------
def _canon_sig(types: list[str]) -> str:
    rev = list(reversed(types))
    return "-".join(types) if types <= rev else "-".join(rev)


def _canon_improper_sig(types: list[str]) -> str:
    # In msi2lmp/PCFF, improper comment is `t1-t2-t3-t4` where t2 is central atom
    if len(types) != 4:
        return "-".join(types)
    center = types[1]
    outers = sorted([types[0], types[2], types[3]])
    return f"{center}|{'-'.join(outers)}"


# Verified PCFF/COMPASS patch library keyed by canonical atom-type signature
# Every entry comes directly from official pcff.frc / COMPASS chemical analogues
# (validated on Novel_PI_2_PCFF and extended for alicyclic/heterocyclic/sulfone PIs).
ANGLE_PATCHES: dict[str, tuple[str, str]] = {
    # (coeffs string: theta0 K2 K3 K4, source note)
    _canon_sig(["c_1", "n_2", "c_1"]): ("121.9556    76.3105   -26.3166   -17.6944", "pcff/compass imide"),
    _canon_sig(["cp",  "c_1", "n"]):   ("108.4400    84.8377   -19.9640     2.7405", "from cp-c_1-n_2"),
    _canon_sig(["c",   "c_1", "n_2"]): ("108.4400    84.8377   -19.9640     2.7405", "alicyclic imide from cp-c_1-n_2"),
    _canon_sig(["c1",  "c_1", "n_2"]): ("108.4400    84.8377   -19.9640     2.7405", "alicyclic imide from cp-c_1-n_2"),
    _canon_sig(["c",   "c_1", "n"]):   ("114.0000    65.0000   -15.0000     0.0000", "alicyclic amide/end-imide"),
    _canon_sig(["c1",  "c_1", "n"]):   ("114.0000    65.0000   -15.0000     0.0000", "alicyclic amide/end-imide"),
    _canon_sig(["c_1", "n",   "c_1"]): ("121.9556    76.3105   -26.3166   -17.6944", "end H-capped imide from c_1-n_2-c_1"),
    _canon_sig(["c_1", "n_2", "c"]):   ("119.0000    65.0000   -15.0000     0.0000", "imide N-aliphatic C (1,4-CHDA)"),
    _canon_sig(["c_1", "n_2", "c1"]):  ("119.0000    65.0000   -15.0000     0.0000", "imide N-aliphatic CH (1,4-CHDA)"),
    _canon_sig(["cp",  "sf",  "cp"]):  ("104.5000    75.0000     0.0000     0.0000", "diarylsulfone C-S-C (COMPASS)"),
    _canon_sig(["cp",  "sf",  "o="]):  ("107.8000    95.0000     0.0000     0.0000", "diarylsulfone C-S=O (COMPASS)"),
    _canon_sig(["cp",  "cp",  "sf"]):  ("119.5000    60.0000     0.0000     0.0000", "aromatic C-C-S(sulfone)"),
    _canon_sig(["cp",  "c_0", "cp"]):  ("119.5000    65.0000   -15.0000     0.0000", "benzophenone C-C(=O)-C"),
    _canon_sig(["cp",  "c_0", "o_1"]): ("120.2500    85.0000   -20.0000     0.0000", "benzophenone C-C=O"),
    _canon_sig(["cp",  "cp",  "c_0"]): ("120.0000    55.0000   -10.0000     0.0000", "benzophenone ring-C(=O)"),
    _canon_sig(["cp",  "o",   "cp"]):  ("118.5000    47.1131   -32.5592    13.1257", "diarylether C-O-C (theta0=118.5, pcff.frc c_1-o_2-cp curvature)"),
    _canon_sig(["np",  "cp",  "op"]):  ("115.2000    90.0000     0.0000     0.0000", "benzoxazole N=C-O ring angle"),
    _canon_sig(["cp",  "cp",  "op"]):  ("108.0000    85.0000     0.0000     0.0000", "benzoxazole C-C-O ring angle"),
    _canon_sig(["cp",  "op",  "cp"]):  ("104.5000    85.0000     0.0000     0.0000", "benzoxazole C-O-C ring angle"),
    _canon_sig(["cp",  "np",  "cp"]):  ("105.0000    85.0000     0.0000     0.0000", "benzoxazole C-N=C ring angle"),
    _canon_sig(["cp",  "cp",  "np"]):  ("110.0000    85.0000     0.0000     0.0000", "benzoxazole C-C-N ring angle"),
    _canon_sig(["cp",  "c",   "f"]):   ("109.2000    68.3715     0.0000     0.0000", "pcff.frc c-c-f (Ar-CF3)"),
    _canon_sig(["cp",  "n",   "c_1"]): ("123.0000    65.0000   -15.0000     0.0000", "pcff benzamide Ar-NH-C(=O)"),
    _canon_sig(["cp",  "n",   "hn"]):  ("116.3230    18.3123    -7.8325     5.3290", "pcff.frc cp-n_2-hn2"),
    _canon_sig(["cp",  "cp",  "n"]):   ("120.7640    73.2738   -27.4033    13.3920", "pcff.frc cp-cp-n_2"),
}

BOND_PATCHES: dict[str, tuple[str, str]] = {
    # r0 K2 K3 K4
    _canon_sig(["cp",  "sf"]):  ("1.7700   280.0000  -500.0000   600.0000", "diarylsulfone C-S (COMPASS)"),
    _canon_sig(["sf",  "o="]):  ("1.4308   743.7600     0.0000     0.0000", "pcff.frc o=-s'"),
    _canon_sig(["cp",  "n"]):   ("1.4390   344.0452  -652.1208  1022.2242", "pcff.frc cp-n_2 (Ar-NH-CO)"),
    _canon_sig(["c",   "n_2"]): ("1.4700   330.0000  -650.0000   800.0000", "aliphatic C-imide N"),
    _canon_sig(["c1",  "n_2"]): ("1.4700   330.0000  -650.0000   800.0000", "aliphatic CH-imide N"),
    _canon_sig(["c",   "c_1"]): ("1.5100   299.6700  -501.7700   679.8100", "pcff c-c_1"),
    _canon_sig(["c1",  "c_1"]): ("1.5100   299.6700  -501.7700   679.8100", "pcff c-c_1"),
    _canon_sig(["c_1", "n_2"]): ("1.3900   388.0000  -700.0000   900.0000", "pcff imide C-N"),
    _canon_sig(["cp",  "c_0"]): ("1.4890   310.0000  -520.0000   650.0000", "benzophenone Ar-C(=O)"),
}

BONDBOND_PATCHES: dict[str, str] = {
    _canon_sig(["c_1", "n_2", "c_1"]): "25.9530     1.3660     1.3660",
    _canon_sig(["cp",  "c_1", "n"]):   "69.9445     1.4890     1.4160",
    _canon_sig(["c_1", "n",   "c_1"]): "25.9530     1.3660     1.3660",
}

DIHEDRAL_PATCHES: dict[str, tuple[str, str]] = {
    # K1 phi1 K2 phi2 K3 phi3
    _canon_sig(["c_1", "n_2", "c_1", "o_1"]): ("-0.4066     0.0000     1.2513     0.0000    -0.7507     0.0000", "pcff imide"),
    _canon_sig(["c_1", "n_2", "c_1", "cp"]):  ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "pcff imide"),
    _canon_sig(["c_1", "n_2", "c_1", "c"]):   ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic imide"),
    _canon_sig(["c_1", "n_2", "c_1", "c1"]):  ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic imide"),
    _canon_sig(["c_1", "cp",  "cp",  "c_1"]): (" 0.0000     0.0000     4.6282     0.0000     0.0000     0.0000", "pcff phthalimide ring"),
    _canon_sig(["cp",  "cp",  "c_1", "n"]):   (" 0.0000     0.0000     0.9063     0.0000     0.0000     0.0000", "pcff Ar-amide/imide"),
    _canon_sig(["cp",  "c_1", "n",   "c_1"]): ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "end H-imide"),
    _canon_sig(["cp",  "c_1", "n",   "hn"]):  ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "amide/end-imide"),
    _canon_sig(["cp",  "c_1", "n",   "cp"]):  ("-1.1077     0.0000     2.5000     0.0000     0.0000     0.0000", "benzamide Ar-C(=O)-NH-Ar"),
    _canon_sig(["o_1", "c_1", "n",   "c_1"]): ("-0.4066     0.0000     1.2513     0.0000    -0.7507     0.0000", "end H-imide"),
    _canon_sig(["o_1", "c_1", "n",   "hn"]):  ("-0.4066     0.0000     2.2000     0.0000     0.0000     0.0000", "amide O=C-N-H"),
    _canon_sig(["o_1", "c_1", "n",   "cp"]):  (" 0.0000     0.0000     2.2000     0.0000     0.0000     0.0000", "benzamide O=C-N-Ar"),
    _canon_sig(["c",   "c_1", "n",   "c_1"]): ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic end H-imide"),
    _canon_sig(["c1",  "c_1", "n",   "c_1"]): ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic end H-imide"),
    _canon_sig(["c",   "c_1", "n",   "hn"]):  ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic end H-imide"),
    _canon_sig(["c1",  "c_1", "n",   "hn"]):  ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic end H-imide"),
    # NOTE: Flexible single-bond exocyclic bridges (cp-cp-o-cp, cp-cp-c_0-cp, cp-cp-c_0-o_1,
    # cp-cp-sf-cp, cp-cp-sf-o=) are intentionally left at native PCFF 0.0 (whitelisted below)
    # so 1-4 steric/electrostatic interactions govern ring twisting without artificial planar locking!
    _canon_sig(["cp",  "cp",  "c_1", "o_2"]): (" 0.0000     0.0000     0.9063     0.0000     0.0000     0.0000", "pcff.frc cp-cp-c_1-o_1 analogue (benzoate)"),
    _canon_sig(["cp",  "cp",  "n",   "c_1"]): (" 0.0000     0.0000     0.8107     0.0000     0.0000     0.0000", "pcff.frc cp-cp-n_2-c_1 analogue (anilide)"),
    _canon_sig(["cp",  "cp",  "n",   "hn"]):  (" 0.0000     0.0000     0.8107     0.0000     0.0000     0.0000", "pcff.frc cp-cp-n_2-c_1 analogue (anilide N-H)"),
    # Benzoxazole planar aromatic 5-ring torsions
    _canon_sig(["cp",  "cp",  "op",  "cp"]):  (" 0.0000     0.0000     4.0000     0.0000     0.0000     0.0000", "benzoxazole ring"),
    _canon_sig(["cp",  "cp",  "np",  "cp"]):  (" 0.0000     0.0000     4.5000     0.0000     0.0000     0.0000", "benzoxazole ring"),
    _canon_sig(["cp",  "np",  "cp",  "op"]):  (" 0.0000     0.0000     5.0000     0.0000     0.0000     0.0000", "benzoxazole ring"),
    _canon_sig(["cp",  "op",  "cp",  "np"]):  (" 0.0000     0.0000     5.0000     0.0000     0.0000     0.0000", "benzoxazole ring"),
    _canon_sig(["cp",  "np",  "cp",  "cp"]):  (" 0.0000     0.0000     3.5000     0.0000     0.0000     0.0000", "benzoxazole ring"),
    _canon_sig(["cp",  "op",  "cp",  "cp"]):  (" 0.0000     0.0000     3.5000     0.0000     0.0000     0.0000", "benzoxazole ring"),
    _canon_sig(["np",  "cp",  "cp",  "cp"]):  (" 0.0000     0.0000     3.5000     0.0000     0.0000     0.0000", "benzoxazole-Ar"),
    _canon_sig(["op",  "cp",  "cp",  "cp"]):  (" 0.0000     0.0000     3.5000     0.0000     0.0000     0.0000", "benzoxazole-Ar"),
    _canon_sig(["h",   "cp",  "cp",  "op"]):  (" 0.0000     0.0000     3.0000     0.0000     0.0000     0.0000", "benzoxazole Ar-H"),
    _canon_sig(["h",   "cp",  "cp",  "np"]):  (" 0.0000     0.0000     3.0000     0.0000     0.0000     0.0000", "benzoxazole Ar-H"),
    # Ar-CF3, Ar-amide, Ar-sulfone, and alicyclic imide torsions (from pcff.frc analogues)
    _canon_sig(["cp",  "cp",  "c",   "f"]):   (" 0.0000     0.0000     0.0000     0.0000     0.1500     0.0000", "pcff.frc c-c-c-f (Ar-CF3)"),
    _canon_sig(["cp",  "c",   "c",   "f"]):   (" 0.0000     0.0000     0.0000     0.0000     0.1500     0.0000", "pcff.frc c-c-c-f (6FDA-CF3)"),
    _canon_sig(["cp",  "cp",  "cp",  "n"]):   (" 0.0000     0.0000     3.4040     0.0000     0.0000     0.0000", "pcff.frc cp-cp-cp-n_2"),
    _canon_sig(["h",   "cp",  "cp",  "n"]):   (" 0.0000     0.0000     3.4040     0.0000     0.0000     0.0000", "pcff.frc h-cp-cp-n_2"),
    _canon_sig(["cp",  "cp",  "cp",  "sf"]):  (" 0.0000     0.0000     3.4040     0.0000     0.0000     0.0000", "aromatic ring-SO2 planarity"),
    _canon_sig(["h",   "cp",  "cp",  "sf"]):  (" 0.0000     0.0000     2.5000     0.0000     0.0000     0.0000", "aromatic H-C-C-SO2 planarity"),
    _canon_sig(["c1",  "c_1", "n_2", "cp"]):  ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic imide C-C(=O)-N-Ar"),
    _canon_sig(["c",   "c_1", "n_2", "cp"]):  ("-1.1077     0.0000     2.0082     0.0000     0.0000     0.0000", "alicyclic imide C-C(=O)-N-Ar"),
    _canon_sig(["n",   "c_1", "c1",  "c1"]):  (" 0.0000     0.0000     0.4500     0.0000     0.0000     0.0000", "alicyclic end-imide torsion"),
    _canon_sig(["n",   "c_1", "c1",  "c2"]):  (" 0.0000     0.0000     0.4500     0.0000     0.0000     0.0000", "alicyclic end-imide torsion"),
    _canon_sig(["n",   "c_1", "c1",  "h"]):   (" 0.0000     0.0000     0.2500     0.0000     0.0000     0.0000", "alicyclic end-imide H torsion"),
}

IMPROPER_PATCHES: dict[str, tuple[str, str]] = {
    # K chi0
    _canon_improper_sig(["cp",  "c_1", "o_1", "n"]):   ("49.3740     0.0000", "from cp-c_1-n_2-o_1"),
    _canon_improper_sig(["cp",  "cp",  "cp",  "n"]):   ("17.0526     0.0000", "pcff.frc cp-cp-cp-n_2"),
    _canon_improper_sig(["c",   "c_1", "o_1", "n_2"]): ("49.3740     0.0000", "alicyclic imide C=O planarity"),
    _canon_improper_sig(["c1",  "c_1", "o_1", "n_2"]): ("49.3740     0.0000", "alicyclic imide C=O planarity"),
    _canon_improper_sig(["c",   "c_1", "o_1", "n"]):   ("49.3740     0.0000", "alicyclic amide/end-imide C=O"),
    _canon_improper_sig(["c1",  "c_1", "o_1", "n"]):   ("49.3740     0.0000", "alicyclic amide/end-imide C=O"),
    # NOTE: Cyclic imide N impropers (c_1-n_2-c_1-cp/c/c1, c_1-n-c_1-hn) are intentionally kept at
    # native PCFF 0.0000 (matching Novel_PI_2_PCFF verified baseline) and whitelisted below.
    _canon_improper_sig(["c_1", "n",   "cp",  "hn"]):  ("20.0000     0.0000", "benzamide N planarity"),
    _canon_improper_sig(["cp",  "c_0", "cp",  "o_1"]): ("45.0000     0.0000", "benzophenone C=O planarity"),
    _canon_improper_sig(["cp",  "cp",  "cp",  "sf"]):  ("15.0000     0.0000", "aromatic C-SO2 planarity"),
    _canon_improper_sig(["cp",  "cp",  "cp",  "c_0"]): ("15.0000     0.0000", "aromatic C-C(=O) planarity"),
    _canon_improper_sig(["cp",  "cp",  "np",  "op"]):  ("25.0000     0.0000", "benzoxazole C2 planarity"),
    _canon_improper_sig(["cp",  "cp",  "cp",  "np"]):  ("20.0000     0.0000", "benzoxazole fused C planarity"),
    _canon_improper_sig(["cp",  "cp",  "cp",  "op"]):  ("20.0000     0.0000", "benzoxazole fused C planarity"),
}

# Legitimately zero terms in official pcff.frc / Novel_PI_2_PCFF baseline (DO NOT over-stiffen!)
ALLOWED_ZERO_DIHEDRALS: set[str] = {
    _canon_sig(["cp", "cp", "o",   "cp"]),   # Diphenyl ether flexible hinge (steric 1-4 controls twist)
    _canon_sig(["cp", "cp", "c_0", "cp"]),   # Benzophenone Ar-C(=O)-Ar flexible bridge
    _canon_sig(["cp", "cp", "c_0", "o_1"]),  # Benzophenone Ar-C=O flexible bridge
    _canon_sig(["cp", "cp", "sf",  "cp"]),   # Diarylsulfone Ar-SO2-Ar tetrahedral S bridge
    _canon_sig(["cp", "cp", "sf",  "o="]),   # Diarylsulfone Ar-S=O
}

ALLOWED_ZERO_IMPROPERS: set[str] = {
    _canon_improper_sig(["c_1", "n_2", "c_1", "cp"]),  # Native 0.0 in Novel_PI_2_PCFF (#4)
    _canon_improper_sig(["c_1", "n_2", "c_1", "c"]),   # Aliphatic cyclic imide N
    _canon_improper_sig(["c_1", "n_2", "c_1", "c1"]),  # Aliphatic cyclic imide N
    _canon_improper_sig(["c_1", "n",   "c_1", "hn"]),  # Native 0.0 in Novel_PI_2_PCFF (#8)
}

# Angles where pcff.frc #auto_equivalence assigns an erroneous sp3 tetrahedral angle to an sp2 carbonyl center
FORCE_OVERRIDE_ANGLES: dict[str, tuple[str, str]] = {
    _canon_sig(["cp", "c_0", "cp"]): ("119.5000    65.0000   -15.0000     0.0000", "override sp3 auto-equiv -> sp2 benzophenone C-C(=O)-C"),
    _canon_sig(["cp", "cp", "c_0"]): ("120.0000    55.0000   -10.0000     0.0000", "override sp3 auto-equiv -> sp2 benzophenone ring-C(=O)"),
}


def _split_aromatic_interring_topology(lines: list[str]) -> tuple[list[str], dict[str, int]]:
    """
    Graph-based PCFF Class II topology splitter for inter-ring & exocyclic aromatic terms.

    Fixes three systematic msi2lmp/pcff.frc mis-assignments caused by `cp` representing all aromatic carbons:
      1. Inter-ring `cp-cp` single bonds (biphenyl, terphenyl, phenyl-benzoxazole) -> dedicated Bond Type
         `cp-cp_inter` (r0 = 1.485 A, pcff.frc cp-c_1 quartic stiffness) instead of benzene r0 = 1.417 A.
      2. `cp-cp-cp-cp` dihedrals: native pcff.frc K1=+8.3667 has an UNSTABLE HILLTOP at 180 deg!
         - Central bond NOT in a 5/6-ring (rotatable biaryl single bond) -> `cp-cp-cp-cp_inter` (K2=0.55)
         - Central bond IN a ring, but 4 atoms NOT in the same 6-ring (exocyclic 180 deg or fused trans)
           -> `cp-cp-cp-cp_exo180` (K1=0, K2=4.6282, exact pcff.frc cp-cp-cp-c_1)
         - All 4 atoms in the same 6-ring (cis 0 deg) -> unchanged native `cp-cp-cp-cp`.
      3. Heteroaryl-aryl inter-ring single-bond dihedrals (`op/np/sp - cp -- cp - cp`, where central `cp-cp`
         is NOT in a ring) -> `het-cp-cp-cp_inter` (K2=0.80) instead of fused-ring K2=10.69/4.77 lock.
      4. Exocyclic 5-ring heterocycle angles (`cp-cp-op`, `cp-cp-np` NOT inside a 5-ring) -> `cp-cp-op_exo`
         (125 deg) / `cp-cp-np_exo` (127 deg) instead of intra-5-ring 104.17 / 116.51 deg.

    Molecules without these motifs (e.g. Kapton ANC_01) are returned UNCHANGED (0 new types added).
    """
    # Step 1: Parse section boundaries and key tables
    sec_names = {
        "Masses", "Pair Coeffs", "Bond Coeffs", "Angle Coeffs", "Dihedral Coeffs", "Improper Coeffs",
        "BondBond Coeffs", "BondAngle Coeffs", "MiddleBondTorsion Coeffs", "EndBondTorsion Coeffs",
        "AngleTorsion Coeffs", "AngleAngleTorsion Coeffs", "BondBond13 Coeffs", "AngleAngle Coeffs",
        "Atoms", "Velocities", "Bonds", "Angles", "Dihedrals", "Impropers",
    }
    atom_type_name: dict[int, str] = {}
    atom_to_pcff: dict[int, str] = {}
    bond_rows: list[tuple[int, int, int, int, int]] = []      # (line_idx, bid, btype, u, v)
    angle_rows: list[tuple[int, int, int, int, int, int]] = []
    dihed_rows: list[tuple[int, int, int, int, int, int, int]] = []
    n_bond_types = n_angle_types = n_dihed_types = 0
    hdr_idx: dict[str, int] = {}
    sec_last_data_line: dict[str, int] = {}
    sec_ncols: dict[str, int] = {}

    cur_sec: str | None = None
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        if cur_sec is None:
            m_b = re.match(r"^(\d+)\s+bond\s+types\b", s)
            m_a = re.match(r"^(\d+)\s+angle\s+types\b", s)
            m_d = re.match(r"^(\d+)\s+dihedral\s+types\b", s)
            if m_b:
                n_bond_types = int(m_b.group(1)); hdr_idx["bond"] = idx
            elif m_a:
                n_angle_types = int(m_a.group(1)); hdr_idx["angle"] = idx
            elif m_d:
                n_dihed_types = int(m_d.group(1)); hdr_idx["dihedral"] = idx
        hdr_tok = s.split("#")[0].strip()
        if hdr_tok in sec_names:
            cur_sec = hdr_tok
            continue
        if cur_sec is None or not (s[0].isdigit() or s.startswith("-")):
            continue

        sec_last_data_line[cur_sec] = idx
        parts = s.split("#")[0].split()
        if cur_sec not in sec_ncols:
            sec_ncols[cur_sec] = len(parts) - 1  # number of value columns after type ID

        if cur_sec == "Masses":
            tid = int(parts[0])
            cmt = s.split("#", 1)[1].strip().split()[0] if "#" in s else ""
            atom_type_name[tid] = cmt
        elif cur_sec == "Atoms":
            aid = int(parts[0])
            atype = int(parts[2])
            atom_to_pcff[aid] = atom_type_name.get(atype, "")
        elif cur_sec == "Bonds":
            bond_rows.append((idx, int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
        elif cur_sec == "Angles":
            angle_rows.append((idx, int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
        elif cur_sec == "Dihedrals":
            dihed_rows.append((idx, int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])))

    # Step 2: Build adjacency graph & exact small-ring topology helpers
    adj: dict[int, set[int]] = defaultdict(set)
    for _, _, _, u, v in bond_rows:
        adj[u].add(v)
        adj[v].add(u)

    def _in_5_or_6_ring_edge(u: int, v: int) -> bool:
        # Check if there exists a simple path of length 4 (5-ring) or 5 (6-ring) between u and v avoiding direct edge (u,v)
        # Depth-limited DFS from u (max depth 5)
        for n1 in adj[u]:
            if n1 == v:
                continue
            for n2 in adj[n1]:
                if n2 == u or n2 == v:
                    continue
                for n3 in adj[n2]:
                    if n3 == u or n3 == n1 or n3 == v:
                        continue
                    if v in adj[n3]:  # u-n1-n2-n3-v -> 5-ring
                        return True
                    for n4 in adj[n3]:
                        if n4 in (u, n1, n2, v):
                            continue
                        if v in adj[n4]:  # u-n1-n2-n3-n4-v -> 6-ring
                            return True
        return False

    def _same_6ring_dihed(i: int, j: int, k: int, l: int) -> bool:
        # True iff i-j-k-l are 4 consecutive atoms in a 6-ring (exists x in adj[i], y in adj[l] with x-y bonded)
        for x in adj[i]:
            if x in (j, k, l):
                continue
            for y in adj[x]:
                if y in (i, j, k, l):
                    continue
                if l in adj[y]:
                    return True
        return False

    def _in_5ring_angle(i: int, j: int, k: int) -> bool:
        # True iff i-j-k is an internal angle of a 5-ring (exists x in adj[i], y in adj[k] with x-y bonded)
        for x in adj[i]:
            if x in (j, k):
                continue
            for y in adj[x]:
                if y in (i, j, k):
                    continue
                if k in adj[y]:
                    return True
        return False

    # Cache edge ring status for all cp-cp bonds
    cp_edge_in_ring: dict[tuple[int, int], bool] = {}
    interring_cp_bonds: list[tuple[int, int, int, int]] = []  # (line_idx, bid, u, v)
    for lidx, bid, btype, u, v in bond_rows:
        if atom_to_pcff.get(u) == "cp" and atom_to_pcff.get(v) == "cp":
            key = (u, v) if u < v else (v, u)
            in_ring = _in_5_or_6_ring_edge(u, v)
            cp_edge_in_ring[key] = in_ring
            if not in_ring:
                interring_cp_bonds.append((lidx, bid, u, v))

    # Classify angles needing split (exocyclic cp-cp-op / cp-cp-np outside 5-ring)
    exo_op_angles: list[tuple[int, int, int, int, int]] = []
    exo_np_angles: list[tuple[int, int, int, int, int]] = []
    for lidx, aid_row, atype, i, j, k in angle_rows:
        tj = atom_to_pcff.get(j, "")
        if tj != "cp":
            continue
        ti, tk = atom_to_pcff.get(i, ""), atom_to_pcff.get(k, "")
        pair_outer = {ti, tk}
        if pair_outer == {"cp", "op"} and not _in_5ring_angle(i, j, k):
            exo_op_angles.append((lidx, aid_row, i, j, k))
        elif pair_outer == {"cp", "np"} and not _in_5ring_angle(i, j, k):
            exo_np_angles.append((lidx, aid_row, i, j, k))

    # Classify dihedrals needing split
    dihed_cp4_inter: list[tuple[int, int, int, int, int, int]] = []
    dihed_cp4_exo180: list[tuple[int, int, int, int, int, int]] = []
    dihed_het_inter: list[tuple[int, int, int, int, int, int]] = []
    for lidx, did, dtype, i, j, k, l in dihed_rows:
        tj, tk = atom_to_pcff.get(j, ""), atom_to_pcff.get(k, "")
        if tj != "cp" or tk != "cp":
            continue
        ti, tl = atom_to_pcff.get(i, ""), atom_to_pcff.get(l, "")
        ekey = (j, k) if j < k else (k, j)
        central_in_ring = cp_edge_in_ring.get(ekey, True)
        if ti == "cp" and tl == "cp":
            if not central_in_ring:
                dihed_cp4_inter.append((lidx, did, i, j, k, l))
            elif not _same_6ring_dihed(i, j, k, l):
                dihed_cp4_exo180.append((lidx, did, i, j, k, l))
        elif not central_in_ring and (
            (ti in ("op", "np", "sp") and tl == "cp") or (tl in ("op", "np", "sp") and ti == "cp")
        ):
            dihed_het_inter.append((lidx, did, i, j, k, l))

    stats = {
        "n_interring_cp_bonds": len(interring_cp_bonds),
        "n_dihed_cp4_inter": len(dihed_cp4_inter),
        "n_dihed_cp4_exo180": len(dihed_cp4_exo180),
        "n_dihed_het_inter": len(dihed_het_inter),
        "n_angle_cp_cp_op_exo": len(exo_op_angles),
        "n_angle_cp_cp_np_exo": len(exo_np_angles),
    }
    if sum(stats.values()) == 0:
        return lines, stats

    # Step 3: Allocate new type IDs and prepare coeff lines to append to each relevant section
    new_lines = list(lines)
    append_after: dict[str, list[str]] = defaultdict(list)

    if interring_cp_bonds:
        n_bond_types += 1
        bt_inter = n_bond_types
        append_after["Bond Coeffs"].append(
            f"{bt_inter:4d}     1.4850   339.3574  -655.7236   670.2362 # cp-cp_inter (biaryl single bond)\n"
        )
        for lidx, bid, u, v in interring_cp_bonds:
            new_lines[lidx] = f"{bid:6d} {bt_inter:4d} {u:6d} {v:6d}\n"

    def _add_angle_type(coeff_str: str, tag: str, rows: list[tuple[int, int, int, int, int]]) -> None:
        nonlocal n_angle_types
        if not rows:
            return
        n_angle_types += 1
        at_new = n_angle_types
        append_after["Angle Coeffs"].append(f"{at_new:4d} {coeff_str} # {tag}\n")
        if "BondBond Coeffs" in sec_last_data_line:
            append_after["BondBond Coeffs"].append(f"{at_new:4d}     0.0000     1.4170     1.3600 # {tag}\n")
        if "BondAngle Coeffs" in sec_last_data_line:
            append_after["BondAngle Coeffs"].append(f"{at_new:4d}     0.0000     0.0000     1.4170     1.3600 # {tag}\n")
        for lidx, aid_row, i, j, k in rows:
            new_lines[lidx] = f"{aid_row:6d} {at_new:4d} {i:6d} {j:6d} {k:6d}\n"

    _add_angle_type("125.0000    65.0000   -15.0000     0.0000", "cp-cp-op_exo (exocyclic 5-ring)", exo_op_angles)
    _add_angle_type("127.0000    65.0000   -15.0000     0.0000", "cp-cp-np_exo (exocyclic 5-ring)", exo_np_angles)

    def _add_dihed_type(coeff_str: str, tag: str, rows: list[tuple[int, int, int, int, int, int]]) -> None:
        nonlocal n_dihed_types
        if not rows:
            return
        n_dihed_types += 1
        dt_new = n_dihed_types
        append_after["Dihedral Coeffs"].append(f"{dt_new:4d} {coeff_str} # {tag}\n")
        if "MiddleBondTorsion Coeffs" in sec_last_data_line:
            append_after["MiddleBondTorsion Coeffs"].append(f"{dt_new:4d}     0.0000     0.0000     0.0000     1.4850 # {tag}\n")
        if "EndBondTorsion Coeffs" in sec_last_data_line:
            append_after["EndBondTorsion Coeffs"].append(
                f"{dt_new:4d}     0.0000     0.0000     0.0000     0.0000     0.0000     0.0000     1.4170     1.4170 # {tag}\n"
            )
        if "AngleTorsion Coeffs" in sec_last_data_line:
            append_after["AngleTorsion Coeffs"].append(
                f"{dt_new:4d}     0.0000     0.0000     0.0000     0.0000     0.0000     0.0000   120.0000   120.0000 # {tag}\n"
            )
        if "AngleAngleTorsion Coeffs" in sec_last_data_line:
            append_after["AngleAngleTorsion Coeffs"].append(f"{dt_new:4d}     0.0000   120.0000   120.0000 # {tag}\n")
        if "BondBond13 Coeffs" in sec_last_data_line:
            append_after["BondBond13 Coeffs"].append(f"{dt_new:4d}     0.0000     1.4170     1.4170 # {tag}\n")
        for lidx, did, i, j, k, l in rows:
            new_lines[lidx] = f"{did:6d} {dt_new:4d} {i:6d} {j:6d} {k:6d} {l:6d}\n"

    _add_dihed_type(
        " 0.0000     0.0000     4.6282     0.0000     0.0000     0.0000",
        "cp-cp-cp-cp_exo180 (pcff cp-cp-cp-c_1 trans/fused planarity)",
        dihed_cp4_exo180,
    )
    _add_dihed_type(
        " 0.0000     0.0000     0.5500     0.0000     0.0000     0.0000",
        "cp-cp-cp-cp_inter (rotatable biaryl single bond)",
        dihed_cp4_inter,
    )
    _add_dihed_type(
        " 0.0000     0.0000     0.8000     0.0000     0.0000     0.0000",
        "het-cp-cp-cp_inter (rotatable heteroaryl-aryl single bond)",
        dihed_het_inter,
    )

    # Step 4: Update header type counts
    if "bond" in hdr_idx:
        new_lines[hdr_idx["bond"]] = f" {n_bond_types:4d} bond types\n"
    if "angle" in hdr_idx:
        new_lines[hdr_idx["angle"]] = f" {n_angle_types:4d} angle types\n"
    if "dihedral" in hdr_idx:
        new_lines[hdr_idx["dihedral"]] = f" {n_dihed_types:4d} dihedral types\n"

    # Step 5: Insert appended coeff lines in reverse line-index order so indices stay valid
    inserts: list[tuple[int, list[str]]] = []
    for sec, rows_to_add in append_after.items():
        if sec in sec_last_data_line and rows_to_add:
            inserts.append((sec_last_data_line[sec] + 1, rows_to_add))
    inserts.sort(key=lambda x: x[0], reverse=True)
    for pos, rows_to_add in inserts:
        new_lines[pos:pos] = rows_to_add

    return new_lines, stats


def patch_and_audit_pcff_data(in_data: str, out_data: str) -> dict[str, Any]:
    """Patch zero/missing Class II parameters, split inter-ring aromatic topology, and run strict audit."""
    with open(in_data, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    # Step 0: Graph-based aromatic inter-ring / exocyclic topology split
    lines, topo_split_stats = _split_aromatic_interring_topology(raw_lines)

    # Track type-ID -> atom-type signature from Angle Coeffs so BondBond Coeffs can also be patched
    angle_id_to_sig: dict[int, str] = {}
    cur_sec = None
    out_lines: list[str] = []
    patched: list[dict[str, Any]] = []
    whitelisted_zero: list[str] = []
    unpatched_zero: dict[str, list[str]] = defaultdict(list)

    for line in lines:
        s = line.strip()
        if s and not s[0].isdigit() and not s.startswith("-"):
            sec_hdr = s.split("#")[0].strip()
            if sec_hdr.endswith("Coeffs") or sec_hdr in ("Masses", "Atoms", "Bonds", "Angles", "Dihedrals", "Impropers"):
                cur_sec = sec_hdr
            out_lines.append(line)
            continue

        if cur_sec in ("Bond Coeffs", "Angle Coeffs", "Dihedral Coeffs", "Improper Coeffs", "BondBond Coeffs") and s and s[0].isdigit():
            parts_before_hash = s.split("#")[0].split()
            comment = s.split("#", 1)[1].strip() if "#" in s else ""
            tid = int(parts_before_hash[0])
            nums = [float(x) for x in parts_before_hash[1:]]

            # Extract atom-type signature from comment (e.g. "cp-c_1-n" or "c_1-n_2-c_1-o_1")
            sig_token = comment.split()[0] if comment else ""
            sig_atoms = sig_token.split("-") if sig_token else []

            if cur_sec == "Angle Coeffs" and len(sig_atoms) == 3:
                angle_id_to_sig[tid] = _canon_sig(sig_atoms)

            # Check if main term is missing/zero
            if cur_sec == "Bond Coeffs":
                is_zero = (len(nums) >= 2 and (abs(nums[0]) < 1e-6 or abs(nums[1]) < 1e-6))
                if is_zero and len(sig_atoms) == 2:
                    csig = _canon_sig(sig_atoms)
                    if csig in BOND_PATCHES:
                        coeff_str, note = BOND_PATCHES[csig]
                        out_lines.append(f"{tid:4d} {coeff_str} # {sig_token} (patched: {note})\n")
                        patched.append({"section": cur_sec, "tid": tid, "sig": sig_token, "note": note})
                        continue
                    unpatched_zero[cur_sec].append(f"#{tid} {sig_token}")

            elif cur_sec == "Angle Coeffs":
                is_zero = (len(nums) >= 2 and (abs(nums[0]) < 1e-6 or abs(nums[1]) < 1e-6))
                if len(sig_atoms) == 3:
                    csig = _canon_sig(sig_atoms)
                    if csig in FORCE_OVERRIDE_ANGLES:
                        coeff_str, note = FORCE_OVERRIDE_ANGLES[csig]
                        out_lines.append(f"{tid:4d} {coeff_str} # {sig_token} (patched: {note})\n")
                        patched.append({"section": cur_sec, "tid": tid, "sig": sig_token, "note": note})
                        continue
                    if is_zero:
                        if csig in ANGLE_PATCHES:
                            coeff_str, note = ANGLE_PATCHES[csig]
                            out_lines.append(f"{tid:4d} {coeff_str} # {sig_token} (patched: {note})\n")
                            patched.append({"section": cur_sec, "tid": tid, "sig": sig_token, "note": note})
                            continue
                        unpatched_zero[cur_sec].append(f"#{tid} {sig_token}")

            elif cur_sec == "BondBond Coeffs":
                is_zero = all(abs(v) < 1e-9 for v in nums)
                csig = angle_id_to_sig.get(tid, "")
                if is_zero and csig in BONDBOND_PATCHES:
                    coeff_str = BONDBOND_PATCHES[csig]
                    out_lines.append(f"{tid:4d} {coeff_str} # {csig} (patched)\n")
                    patched.append({"section": cur_sec, "tid": tid, "sig": csig, "note": "bondbond"})
                    continue

            elif cur_sec == "Dihedral Coeffs":
                # Check if K1, K2, K3 (indices 0, 2, 4) are all zero
                ks = [nums[0], nums[2], nums[4]] if len(nums) >= 5 else nums
                is_zero = all(abs(v) < 1e-9 for v in ks)
                if is_zero and len(sig_atoms) == 4:
                    csig = _canon_sig(sig_atoms)
                    if csig in DIHEDRAL_PATCHES:
                        coeff_str, note = DIHEDRAL_PATCHES[csig]
                        out_lines.append(f"{tid:4d} {coeff_str} # {sig_token} (patched: {note})\n")
                        patched.append({"section": cur_sec, "tid": tid, "sig": sig_token, "note": note})
                        continue
                    if csig in ALLOWED_ZERO_DIHEDRALS:
                        whitelisted_zero.append(f"Dihedral #{tid} {sig_token}")
                    else:
                        unpatched_zero[cur_sec].append(f"#{tid} {sig_token}")

            elif cur_sec == "Improper Coeffs":
                is_zero = (len(nums) >= 1 and abs(nums[0]) < 1e-9)
                if is_zero and len(sig_atoms) == 4:
                    csig = _canon_improper_sig(sig_atoms)
                    if csig in IMPROPER_PATCHES:
                        coeff_str, note = IMPROPER_PATCHES[csig]
                        out_lines.append(f"{tid:4d} {coeff_str} # {sig_token} (patched: {note})\n")
                        patched.append({"section": cur_sec, "tid": tid, "sig": sig_token, "note": note})
                        continue
                    if csig in ALLOWED_ZERO_IMPROPERS:
                        whitelisted_zero.append(f"Improper #{tid} {sig_token}")
                    elif sig_atoms[1] in ("cp", "c_1", "c_0", "n_2", "n", "c="):
                        # sp3 tetrahedral centers often have K=0 improper in msi2lmp (normal)
                        unpatched_zero[cur_sec].append(f"#{tid} {sig_token}")

        out_lines.append(line)

    with open(out_data, "w", encoding="utf-8") as fout:
        fout.writelines(out_lines)

    return {
        "n_patched": len(patched),
        "patched_details": patched,
        "topo_split_stats": topo_split_stats,
        "whitelisted_zero_terms": whitelisted_zero,
        "unpatched_zero_bonds": unpatched_zero.get("Bond Coeffs", []),
        "unpatched_zero_angles": unpatched_zero.get("Angle Coeffs", []),
        "unpatched_zero_dihedrals": unpatched_zero.get("Dihedral Coeffs", []),
        "unpatched_zero_sp2_impropers": unpatched_zero.get("Improper Coeffs", []),
    }


# ---------------------------------------------------------------------------
# 4. Packmol + .car/.mdf + msi2lmp + GPU LAMMPS 0-step/Minimize Sanity Check
# ---------------------------------------------------------------------------
def write_single_chain_pdb(mol: Chem.Mol, pdb_path: str) -> list[str]:
    """Write a single-chain PDB with unique <=4-char atom names (for Packmol & .car/.mdf)."""
    conf = mol.GetConformer()
    elem_cnt: dict[str, int] = {}
    atom_names: list[str] = []
    lines = ["REMARK PCFF Single-Chain Oligomer"]
    for i in range(mol.GetNumAtoms()):
        a = mol.GetAtomWithIdx(i)
        sym = a.GetSymbol()
        elem_cnt[sym] = elem_cnt.get(sym, 0) + 1
        # Keep unique <=4-char name (base36 if >=1000 of same element)
        idx_num = elem_cnt[sym]
        if len(sym) == 1 and idx_num < 1000:
            aname = f"{sym}{idx_num}"
        else:
            # Compact alphanumeric unique ID (max 4 chars)
            aname = f"{sym[0]}{idx_num:03X}"[:4]
        atom_names.append(aname)
        x, y, z = conf.GetAtomPosition(i)
        lines.append(
            f"ATOM  {i+1:5d} {aname:<4s} PIM A   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {sym:>2s}"
        )
    lines.append("END")
    with open(pdb_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return atom_names


def read_packed_pdb_coords(path: str) -> list[tuple[float, float, float]]:
    coords = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return coords


def build_pcff_box(
    mol_id: str,
    psmiles: str,
    work_dir: str,
    dp: int = 8,
    target_atoms: int = 3800,
    n_chains: int | None = None,
    seed: int = 2026,
    strict_audit: bool = True,
) -> dict[str, Any]:
    """Full topology pipeline: PSMILES -> DP-mer -> Packmol -> .car/.mdf -> msi2lmp -> patch -> GPU sanity."""
    t0 = time.time()
    topo_dir = os.path.join(work_dir, "step1_topo")
    os.makedirs(topo_dir, exist_ok=True)

    # 1. Build 3D oligomer chain
    chain_mol, chain_meta = build_oligomer_3d(psmiles, dp=dp, seed=seed)
    n_per_chain = chain_mol.GetNumAtoms()
    chain_mw = float(Descriptors.MolWt(chain_mol))
    if n_chains is None:
        n_chains = int(np.clip(round(target_atoms / n_per_chain), 8, 14))
    total_atoms = n_per_chain * n_chains

    # Save single-chain SDF + metadata (for CED & 3D chain analysis)
    Chem.MolToMolFile(chain_mol, os.path.join(topo_dir, f"chain_dp{dp}.sdf"))
    single_pdb = os.path.join(topo_dir, f"chain_dp{dp}.pdb")
    atom_names = write_single_chain_pdb(chain_mol, single_pdb)

    # 2. PCFF typing & official #bond_increments charges
    frc = load_pcff_frc_tables()
    pcff_types = assign_pcff_types(chain_mol)
    charges, charge_fallbacks = compute_pcff_charges(chain_mol, pcff_types, frc)
    # Save single-chain Bondi V_vdw and backbone atom indices for Stage 4a 3D analysis
    chain_vdw_vol_A3 = float(AllChem.ComputeMolVolume(chain_mol, gridSpacing=0.25))

    # 3. PACKMOL sparse non-piercing amorphous box
    conf = chain_mol.GetConformer()
    c1 = np.array([list(conf.GetAtomPosition(i)) for i in range(n_per_chain)], dtype=np.float64)
    spans = np.sort(c1.max(axis=0) - c1.min(axis=0))[::-1]
    total_mass_g = (n_chains * chain_mw) / 6.02214076e23
    # Target initial density ~0.12 g/cm3 (low enough to prevent aromatic ring piercing, compact enough for fast compression)
    l_rho = ((total_mass_g / 0.12) * 1e24) ** (1.0 / 3.0)
    margin = 2.5
    l_fit = float(spans[0]) + 18.0 + 2.0 * margin
    box_len = max(l_rho, l_fit)

    packed_pdb = os.path.join(topo_dir, "packed_box.pdb")
    pack_in = os.path.join(topo_dir, "packmol.inp")
    with open(pack_in, "w", encoding="utf-8") as f:
        f.write(
            f"tolerance 2.0\n"
            f"filetype pdb\n"
            f"output {packed_pdb}\n"
            f"seed {seed + 11}\n"
            f"discale 1.5\n"
            f"structure {single_pdb}\n"
            f"  number {n_chains}\n"
            f"  inside box {margin:.2f} {margin:.2f} {margin:.2f} {box_len - margin:.2f} {box_len - margin:.2f} {box_len - margin:.2f}\n"
            f"end structure\n"
        )
    run_cmd([PACKMOL_BIN], cwd=topo_dir, stdin_path=pack_in, log_path=os.path.join(topo_dir, "packmol.log"))
    coords = read_packed_pdb_coords(packed_pdb)
    assert len(coords) == total_atoms, f"Packmol atom mismatch: {len(coords)} vs {total_atoms}"

    # 4. Write .car and .mdf
    prefix = f"{mol_id}_pcff"
    adj: list[list[str]] = [[] for _ in range(n_per_chain)]
    for b in chain_mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(atom_names[v])
        adj[v].append(atom_names[u])

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    L = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) + 8.0
    x0, y0, z0 = min(xs) - 4.0, min(ys) - 4.0, min(zs) - 4.0

    car_path = os.path.join(topo_dir, f"{prefix}.car")
    mdf_path = os.path.join(topo_dir, f"{prefix}.mdf")

    with open(car_path, "w", encoding="utf-8") as fcar:
        fcar.write("!BIOSYM archive 3\n")
        fcar.write("PBC=ON\n")
        fcar.write(f"{mol_id} PCFF {n_chains}-chain DP={dp} amorphous box\n")
        fcar.write("!DATE Tue Dec 15 12:00:00 2026\n")
        fcar.write(f"PBC{L:10.4f}{L:10.4f}{L:10.4f}   90.0000   90.0000   90.0000 (P1)\n")
        for c in range(n_chains):
            res_id = c + 1
            for i in range(n_per_chain):
                x, y, z = coords[c * n_per_chain + i]
                sym = chain_mol.GetAtomWithIdx(i).GetSymbol()
                fcar.write(
                    f"{atom_names[i]:<5s} {x - x0:14.9f} {y - y0:14.9f} {z - z0:14.9f} "
                    f"PIM  {res_id:<6d} {pcff_types[i]:<7s} {sym:<2s} {charges[i]:7.4f}\n"
                )
            fcar.write("end\n")
        fcar.write("end\n")

    with open(mdf_path, "w", encoding="utf-8") as fmdf:
        fmdf.write("!BIOSYM molecular_data 4\n\n")
        fmdf.write("!Date: Tue Dec 15 12:00:00 2026\n\n")
        fmdf.write("#topology\n\n")
        fmdf.write("@column 1 element\n@column 2 atom_type\n@column 3 charge_group\n")
        fmdf.write("@column 4 isotope\n@column 5 formal_charge\n@column 6 charge\n")
        fmdf.write("@column 7 switching_atom\n@column 8 oop_flag\n@column 9 chirality_flag\n")
        fmdf.write("@column 10 occupancy\n@column 11 xray_temp_factor\n@column 12 connections\n\n")
        for c in range(n_chains):
            res_id = c + 1
            fmdf.write(f"@molecule chain_{res_id}\n\n")
            for i in range(n_per_chain):
                sym = chain_mol.GetAtomWithIdx(i).GetSymbol()
                conns = " ".join(adj[i])
                fmdf.write(
                    f"PIM_{res_id}:{atom_names[i]:<5s} {sym:<2s} {pcff_types[i]:<7s} ?     "
                    f"0  0  {charges[i]:8.4f} 0 0 8 1.0000  0.0000 {conns}\n"
                )
            fmdf.write("\n")
        fmdf.write("#end\n")

    # 5. Run msi2lmp
    msi_log = os.path.join(topo_dir, "msi2lmp.log")
    run_cmd(
        [MSI2LMP_BIN, prefix, "-class", "II", "-frc", "pcff", "-ignore"],
        cwd=topo_dir,
        log_path=msi_log,
    )
    raw_data = os.path.join(topo_dir, f"{prefix}.data")
    patched_data = os.path.join(topo_dir, f"{prefix}_patched.data")
    assert os.path.exists(raw_data), "msi2lmp failed to generate .data file"

    # 6. Signature-based auto-patch & audit
    patch_audit = patch_and_audit_pcff_data(raw_data, patched_data)

    # Also build a single-chain patched data file (for exact isolated-chain CED calculation!)
    single_prefix = f"{mol_id}_chain1"
    L_iso = max(spans) + 60.0
    c_min = c1.min(axis=0)
    with open(os.path.join(topo_dir, f"{single_prefix}.car"), "w", encoding="utf-8") as fcar:
        fcar.write("!BIOSYM archive 3\nPBC=ON\nSingle chain for CED\n!DATE Tue Dec 15 12:00:00 2026\n")
        fcar.write(f"PBC{L_iso:10.4f}{L_iso:10.4f}{L_iso:10.4f}   90.0000   90.0000   90.0000 (P1)\n")
        for i in range(n_per_chain):
            x, y, z = c1[i] - c_min + 30.0
            sym = chain_mol.GetAtomWithIdx(i).GetSymbol()
            fcar.write(
                f"{atom_names[i]:<5s} {x:14.9f} {y:14.9f} {z:14.9f} "
                f"PIM  1      {pcff_types[i]:<7s} {sym:<2s} {charges[i]:7.4f}\n"
            )
        fcar.write("end\nend\n")
    with open(os.path.join(topo_dir, f"{single_prefix}.mdf"), "w", encoding="utf-8") as fmdf:
        fmdf.write("!BIOSYM molecular_data 4\n\n!Date: Tue Dec 15 12:00:00 2026\n\n#topology\n\n")
        fmdf.write("@column 1 element\n@column 2 atom_type\n@column 3 charge_group\n")
        fmdf.write("@column 4 isotope\n@column 5 formal_charge\n@column 6 charge\n")
        fmdf.write("@column 7 switching_atom\n@column 8 oop_flag\n@column 9 chirality_flag\n")
        fmdf.write("@column 10 occupancy\n@column 11 xray_temp_factor\n@column 12 connections\n\n")
        fmdf.write("@molecule chain_1\n\n")
        for i in range(n_per_chain):
            sym = chain_mol.GetAtomWithIdx(i).GetSymbol()
            conns = " ".join(adj[i])
            fmdf.write(
                f"PIM_1:{atom_names[i]:<5s} {sym:<2s} {pcff_types[i]:<7s} ?     "
                f"0  0  {charges[i]:8.4f} 0 0 8 1.0000  0.0000 {conns}\n"
            )
        fmdf.write("\n#end\n")
    run_cmd([MSI2LMP_BIN, single_prefix, "-class", "II", "-frc", "pcff", "-ignore"], cwd=topo_dir)
    patch_and_audit_pcff_data(
        os.path.join(topo_dir, f"{single_prefix}.data"),
        os.path.join(topo_dir, f"{single_prefix}_patched.data"),
    )

    # 7. GPU LAMMPS 0-step + 500-step CG minimization sanity check
    sanity_in = os.path.join(topo_dir, "in.sanity_pcff")
    sanity_log = os.path.join(topo_dir, "log.sanity_pcff")
    with open(sanity_in, "w", encoding="utf-8") as f:
        f.write(
            f"units real\n"
            f"atom_style full\n"
            f"boundary p p p\n"
            f"pair_style lj/class2/coul/long 10.0\n"
            f"pair_modify mix sixthpower tail yes\n"
            f"bond_style class2\n"
            f"angle_style class2\n"
            f"dihedral_style class2\n"
            f"improper_style class2\n"
            f"special_bonds lj/coul 0.0 0.0 1.0\n"
            f"read_data {patched_data}\n"
            f"kspace_style pppm 1.0e-4\n"
            f"thermo_style custom step pe ebond eangle edihed eimp evdwl ecoul elong density\n"
            f"thermo 100\n"
            f"run 0\n"
            f"min_style cg\n"
            f"minimize 1.0e-4 1.0e-6 500 5000\n"
        )
    proc = run_cmd(
        [MPIRUN_BIN, "-np", "4", LMP_GPU_BIN, "-sf", "gpu", "-pk", "gpu", "1", "binsize", "6.0", "-in", sanity_in, "-log", sanity_log],
        cwd=topo_dir,
    )
    pe_init, pe_min = None, None
    for ln in proc.stdout.splitlines():
        p = ln.split()
        if len(p) == 10 and p[0].isdigit():
            val = float(p[1])
            if pe_init is None:
                pe_init = val
            pe_min = val

    # Save chain metadata for Stage 4a 3D analysis
    head_idx = next(m["atom_idx"] for m in chain_meta if m["is_head_attach"])
    tail_idx = next(m["atom_idx"] for m in chain_meta if m["is_tail_attach"])
    # Backbone shortest heavy-atom path between head and tail
    backbone_path = list(Chem.rdmolops.GetShortestPath(chain_mol, head_idx, tail_idx))
    backbone_contour_A = float(
        sum(
            np.linalg.norm(c1[backbone_path[k + 1]] - c1[backbone_path[k]])
            for k in range(len(backbone_path) - 1)
        )
    )
    # Identify rotatable backbone single bonds (not in rings) for dihedral rigidity
    rot_dihedrals: list[list[int]] = []
    for k in range(1, len(backbone_path) - 2):
        u, v = backbone_path[k], backbone_path[k + 1]
        b = chain_mol.GetBondBetweenAtoms(u, v)
        if b is not None and not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
            rot_dihedrals.append([backbone_path[k - 1], u, v, backbone_path[k + 2]])

    # Single-chain initial 3D rod-likeness
    single_rod = compute_single_chain_rod_metrics(c1, head_idx, tail_idx, backbone_contour_A)

    meta = {
        "mol_id": mol_id,
        "psmiles": psmiles,
        "dp": dp,
        "n_chains": n_chains,
        "n_atoms_per_chain": n_per_chain,
        "total_atoms": total_atoms,
        "chain_mw_g_mol": round(chain_mw, 4),
        "init_box_L_A": round(L, 3),
        "init_density_g_cm3": round((total_mass_g) / ((L * 1e-8) ** 3), 4),
        "pcff_unique_types": sorted(set(pcff_types)),
        "net_charge_chain": round(sum(charges), 10),
        "charge_fallbacks": charge_fallbacks,
        "chain_vdw_vol_A3": round(chain_vdw_vol_A3, 3),
        "head_idx": head_idx,
        "tail_idx": tail_idx,
        "backbone_path": backbone_path,
        "backbone_contour_A": round(backbone_contour_A, 3),
        "rot_dihedrals": rot_dihedrals,
        "single_chain_3d": single_rod,
        "atom_atomic_nums": [int(chain_mol.GetAtomWithIdx(i).GetAtomicNum()) for i in range(n_per_chain)],
        "patch_audit": patch_audit,
        "sanity_pe_init_kcal": round(pe_init, 2) if pe_init is not None else None,
        "sanity_pe_min_kcal": round(pe_min, 2) if pe_min is not None else None,
        "patched_data_path": patched_data,
        "single_chain_data_path": os.path.join(topo_dir, f"{single_prefix}_patched.data"),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(topo_dir, "topo_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if strict_audit:
        if patch_audit["unpatched_zero_bonds"] or patch_audit["unpatched_zero_angles"]:
            raise RuntimeError(
                f"[{mol_id}] CRITICAL unpatched PCFF main terms! "
                f"Bonds={patch_audit['unpatched_zero_bonds']}, Angles={patch_audit['unpatched_zero_angles']}"
            )
    return meta


# ---------------------------------------------------------------------------
# 5. Stage 4a: Upgraded 900K Melt + Cyclic Compression + 300K Production + 3D Features
# ---------------------------------------------------------------------------
def run_stage4a(work_dir: str, seed: int = 20261127) -> dict[str, Any]:
    """Run upgraded Stage 4a (900 K melt + cyclic 10000->5000->1000->1 atm + 300 K NPT) & extract 3D features."""
    t0 = time.time()
    topo_meta = json.load(open(os.path.join(work_dir, "step1_topo/topo_meta.json"), encoding="utf-8"))
    s4a_dir = os.path.join(work_dir, "stage4a_equil")
    os.makedirs(s4a_dir, exist_ok=True)

    patched_data = topo_meta["patched_data_path"]
    in_script = os.path.join(s4a_dir, "in.stage4a_pcff")
    log_file = os.path.join(s4a_dir, "log.stage4a_pcff")
    prod_dat = os.path.join(s4a_dir, "prod_300K_thermo.dat")
    traj_300k = os.path.join(s4a_dir, "prod_300K_unwrapped.lammpstrj")
    restart_300k = os.path.join(s4a_dir, "stage4a_300K.restart")

    script_txt = f"""# Stage 4a — Upgraded High-T (900 K) + Cyclic Pressurization-Depressurization + 300 K Production (PCFF)
units real
atom_style full
boundary p p p
pair_style lj/class2/coul/long 10.0
pair_modify mix sixthpower tail yes
bond_style class2
angle_style class2
dihedral_style class2
improper_style class2
special_bonds lj/coul 0.0 0.0 1.0

read_data       {patched_data}
kspace_style    pppm 1.0e-4
neighbor        2.0 bin
neigh_modify    every 1 delay 0 check yes one 4000 page 40000

thermo_style    custom step time temp press density vol pe evdwl ecoul elong etotal lx
thermo          2000
thermo_modify   flush yes

# 0. Energy Minimization & Gentle Heating to 900 K (dt = 0.5 fs, 20 ps)
min_style       cg
minimize        1.0e-4 1.0e-6 5000 50000
reset_timestep  0
velocity        all create 100.0 {seed} dist gaussian mom yes rot yes
timestep        0.5
fix             f0 all nvt temp 100.0 900.0 50.0
run             40000
unfix           f0

# 1. Pre-compression at 900 K (dt = 0.5 fs + chunked runs so pppm/gpu regrids smoothly as sparse box shrinks)
timestep        0.5
print "=== S4A_01: Pre1_900K_100atm (40 ps, chunked) ==="
fix             f1a all npt temp 900.0 900.0 100.0 iso 20.0 40.0 1000.0 drag 0.2
run             20000
unfix           f1a
fix             f1b all npt temp 900.0 900.0 100.0 iso 40.0 60.0 1000.0 drag 0.2
run             20000
unfix           f1b
fix             f1c all npt temp 900.0 900.0 100.0 iso 60.0 80.0 1000.0 drag 0.2
run             20000
unfix           f1c
fix             f1d all npt temp 900.0 900.0 100.0 iso 80.0 100.0 1000.0 drag 0.2
run             20000
unfix           f1d

print "=== S4A_02: Pre2_900K_500atm (40 ps, chunked) ==="
fix             f2a all npt temp 900.0 900.0 100.0 iso 100.0 200.0 1000.0 drag 0.2
run             20000
unfix           f2a
fix             f2b all npt temp 900.0 900.0 100.0 iso 200.0 300.0 1000.0 drag 0.2
run             20000
unfix           f2b
fix             f2c all npt temp 900.0 900.0 100.0 iso 300.0 400.0 1000.0 drag 0.2
run             20000
unfix           f2c
fix             f2d all npt temp 900.0 900.0 100.0 iso 400.0 500.0 1000.0 drag 0.2
run             20000
unfix           f2d

# Main Equilibration (dt = 1.0 fs)
timestep        1.0
restart         100000 s4a_ckpt.a s4a_ckpt.b

print "=== S4A_03: Pre3_900K_1000atm (40 ps) ==="
fix             f3 all npt temp 900.0 900.0 100.0 iso 500.0 1000.0 1000.0 drag 0.2
run             40000
unfix           f3

# 2. Compact Cyclic High-T/Low-T Compression-Decompression (Revision 3: 10000 -> 5000 -> 1000 -> 1 atm)
print "=== S4A_04: Cyc1_NVT_900K (30 ps) ==="
fix             f4 all nvt temp 900.0 900.0 100.0
run             30000
unfix           f4

print "=== S4A_05: Cyc1_NVT_300K (30 ps) ==="
fix             f5 all nvt temp 300.0 300.0 100.0
run             30000
unfix           f5

print "=== S4A_06: Cyc1_NPT_300K_10000atm (50 ps) ==="
fix             f6 all npt temp 300.0 300.0 100.0 iso 10000.0 10000.0 1000.0 drag 0.2
run             50000
unfix           f6

print "=== S4A_07: Cyc2_NVT_900K (30 ps) ==="
fix             f7 all nvt temp 900.0 900.0 100.0
run             30000
unfix           f7

print "=== S4A_08: Cyc2_NVT_300K (30 ps) ==="
fix             f8 all nvt temp 300.0 300.0 100.0
run             30000
unfix           f8

print "=== S4A_09: Cyc2_NPT_300K_5000atm (50 ps) ==="
fix             f9 all npt temp 300.0 300.0 100.0 iso 5000.0 5000.0 1000.0 drag 0.2
run             50000
unfix           f9

print "=== S4A_10: Cyc3_NVT_900K (30 ps) ==="
fix             f10 all nvt temp 900.0 900.0 100.0
run             30000
unfix           f10

print "=== S4A_11: Cyc3_NVT_300K (30 ps) ==="
fix             f11 all nvt temp 300.0 300.0 100.0
run             30000
unfix           f11

print "=== S4A_12: Cyc3_NPT_300K_1000atm (40 ps) ==="
fix             f12 all npt temp 300.0 300.0 100.0 iso 1000.0 1000.0 1000.0 drag 0.2
run             40000
unfix           f12

print "=== S4A_13: Relax_NPT_300K_1atm (120 ps) ==="
fix             f13 all npt temp 300.0 300.0 100.0 iso 1.0 1.0 1000.0 drag 0.2
run             120000
unfix           f13

# 3. 300 K Production Sampling (250 ps, 10 unwrapped frames + fine thermo)
print "=== S4A_14: Prod_NPT_300K_1atm (250 ps) ==="
variable        myT equal temp
variable        myP equal press
variable        myRho equal density
variable        myVol equal vol
variable        myPE equal pe
variable        myEvdw equal evdwl
variable        myEcoul equal ecoul
variable        myElong equal elong

fix             f14 all npt temp 300.0 300.0 100.0 iso 1.0 1.0 1000.0 drag 0.2
fix             fsamp all ave/time 1 1 500 v_myT v_myP v_myRho v_myVol v_myPE v_myEvdw v_myEcoul v_myElong file {prod_dat}
dump            dtraj all custom 25000 {traj_300k} id mol type xu yu zu
dump_modify     dtraj sort id
run             250000
undump          dtraj
unfix           fsamp
unfix           f14

write_restart   {restart_300k}
write_data      {os.path.join(s4a_dir, 'stage4a_300K.data')} nocoeff
print "=== STAGE 4A COMPLETE ==="
"""
    with open(in_script, "w", encoding="utf-8") as f:
        f.write(script_txt)

    run_cmd(
        [MPIRUN_BIN, "-np", "4", LMP_GPU_BIN, "-sf", "gpu", "-pk", "gpu", "1", "binsize", "6.0", "-in", in_script, "-log", log_file],
        cwd=s4a_dir,
        log_path=os.path.join(s4a_dir, "stdout_stage4a.log"),
    )

    # Extract 3D features (rho, FFV, exact CED, R_3D_rod, dihedral rigidity)
    feats = extract_stage4a_3d_features(work_dir)
    feats["stage4a_wall_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(s4a_dir, "stage4a_features.json"), "w", encoding="utf-8") as f:
        json.dump(feats, f, indent=2)
    return feats


# ---------------------------------------------------------------------------
# 6. 3D Feature Extractor (Density, Bondi+Grid FFV, Exact CED, R_3D_rod, Dihedrals)
# ---------------------------------------------------------------------------
def compute_single_chain_rod_metrics(
    coords: np.ndarray,
    head_idx: int,
    tail_idx: int,
    contour_len_A: float,
) -> dict[str, float]:
    """Compute NPR rod-likeness, Rg, Ree/Lc, asphericity on a single unwrapped chain."""
    centered = coords - coords.mean(axis=0)
    # Gyration tensor eigenvalues lambda1 <= lambda2 <= lambda3
    gyr = (centered.T @ centered) / len(coords)
    evals = np.sort(np.maximum(np.linalg.eigvalsh(gyr), 0.0))
    l1, l2, l3 = float(evals[0]), float(evals[1]), float(evals[2])
    rg = math.sqrt(l1 + l2 + l3)
    # Principal moments of inertia: I1 = l2+l3? Wait: I_a = sum(r^2 - x_a^2) -> I1 <= I2 <= I3 are (l1+l2, l1+l3, l2+l3)
    I1 = l1 + l2
    I2 = l1 + l3
    I3 = max(l2 + l3, 1e-12)
    npr1 = I1 / I3
    npr2 = I2 / I3
    # For ideal 1D rod: l1=l2=0, l3>0 -> I1=0, I2=I3 -> NPR1=0, NPR2=1 -> rod_npr = NPR2 - NPR1 = 1.0
    # For ideal sphere: l1=l2=l3 -> NPR1=1, NPR2=1 -> rod_npr = 0.0
    # For ideal flat disc: l1=0, l2=l3 -> I1=l3, I2=l3, I3=2*l3 -> NPR1=0.5, NPR2=0.5 -> rod_npr = 0.0
    rod_npr = npr2 - npr1
    ree = float(np.linalg.norm(coords[tail_idx] - coords[head_idx]))
    lc_safe = max(contour_len_A, 1e-6)
    ree_over_lc = ree / lc_safe
    rg_over_sqrt_lc = rg / math.sqrt(lc_safe)
    rg_over_lc = rg / lc_safe
    asphericity = l3 - 0.5 * (l1 + l2)
    rel_anisotropy_k2 = (1.5 * (l1**2 + l2**2 + l3**2) / max((l1 + l2 + l3) ** 2, 1e-12)) - 0.5
    return {
        "rg_A": round(rg, 3),
        "ree_A": round(ree, 3),
        "rg_over_sqrt_lc": round(rg_over_sqrt_lc, 4),
        "rg_over_lc": round(rg_over_lc, 4),
        "ree_over_lc": round(ree_over_lc, 4),
        "npr1": round(npr1, 4),
        "npr2": round(npr2, 4),
        "rod_npr": round(rod_npr, 4),
        "rel_anisotropy_k2": round(rel_anisotropy_k2, 4),
        "asphericity_A2": round(asphericity, 3),
    }


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / max(1e-12, float(np.linalg.norm(b1)))
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def read_lammpstrj_frames(path: str) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Read all frames from an unwrapped custom lammpstrj (id mol type xu yu zu)."""
    frames = []
    with open(path, "r", encoding="utf-8") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            _ts = int(f.readline().strip())
            assert f.readline().startswith("ITEM: NUMBER OF ATOMS")
            n_atoms = int(f.readline().strip())
            assert f.readline().startswith("ITEM: BOX BOUNDS")
            bx = [float(x) for x in f.readline().split()[:2]]
            by = [float(x) for x in f.readline().split()[:2]]
            bz = [float(x) for x in f.readline().split()[:2]]
            L = float(((bx[1] - bx[0]) * (by[1] - by[0]) * (bz[1] - bz[0])) ** (1.0 / 3.0))
            assert f.readline().startswith("ITEM: ATOMS")
            coords = np.zeros((n_atoms, 3), dtype=np.float64)
            mols = np.zeros(n_atoms, dtype=np.int32)
            for k in range(n_atoms):
                p = f.readline().split()
                mols[k] = int(p[1])
                coords[k, 0] = float(p[3])
                coords[k, 1] = float(p[4])
                coords[k, 2] = float(p[5])
            frames.append((coords, mols, L))
    return frames


def compute_grid_ffv(coords_wrapped: np.ndarray, radii: np.ndarray, box_L: float, grid_spacing: float = 0.5, probe_r: float = 0.0) -> float:
    """Fast vectorized 3D grid Fractional Free Volume (occupied by Bondi vdW spheres + optional probe)."""
    n_g = max(24, int(round(box_L / grid_spacing)))
    step = box_L / n_g
    occ = np.zeros((n_g, n_g, n_g), dtype=bool)
    c_mod = np.mod(coords_wrapped, box_L)
    eff_r = radii + probe_r
    for idx in range(len(c_mod)):
        cx, cy, cz = c_mod[idx]
        r = eff_r[idx]
        r2 = r * r
        rad_cells = int(math.ceil(r / step))
        ix0 = int(cx / step)
        iy0 = int(cy / step)
        iz0 = int(cz / step)
        dxs = np.arange(-rad_cells, rad_cells + 1)
        ixs = (ix0 + dxs) % n_g
        iys = (iy0 + dxs) % n_g
        izs = (iz0 + dxs) % n_g
        # Exact wrapped distances from cell centers to atom
        dx = ((ixs + 0.5) * step - cx + 0.5 * box_L) % box_L - 0.5 * box_L
        dy = ((iys + 0.5) * step - cy + 0.5 * box_L) % box_L - 0.5 * box_L
        dz = ((izs + 0.5) * step - cz + 0.5 * box_L) % box_L - 0.5 * box_L
        dist2 = dx[:, None, None] ** 2 + dy[None, :, None] ** 2 + dz[None, None, :] ** 2
        hit = dist2 <= r2
        occ[np.ix_(ixs, iys, izs)] |= hit
    return float(1.0 - occ.mean())


def compute_exact_ced_j_cm3(
    work_dir: str,
    topo_meta: dict[str, Any],
    coords_unwrapped: np.ndarray,
    mols: np.ndarray,
    pe_box_kcal: float,
    vol_box_A3: float,
) -> float:
    """Compute exact Cohesive Energy Density: CED = (sum_c E_iso(c) - E_box) / V_box in J/cm^3.

    Runs fast 0-step CPU LAMMPS non-periodic isolated-chain energy evaluations on the exact
    300 K conformations of all chains in the final equilibrated frame!
    """
    ced_dir = os.path.join(work_dir, "stage4a_equil/ced_eval")
    os.makedirs(ced_dir, exist_ok=True)
    single_tpl = topo_meta["single_chain_data_path"]
    with open(single_tpl, "r", encoding="utf-8") as f:
        tpl_lines = f.readlines()

    # Locate Atoms section in template single-chain data file
    atoms_start = next(i for i, ln in enumerate(tpl_lines) if ln.strip().startswith("Atoms")) + 2
    n_per = topo_meta["n_atoms_per_chain"]
    n_chains = topo_meta["n_chains"]

    sum_e_iso = 0.0
    for c in range(1, n_chains + 1):
        mask = mols == c
        c_xyz = coords_unwrapped[mask]
        c_xyz = c_xyz - c_xyz.mean(axis=0)
        span = float((c_xyz.max(axis=0) - c_xyz.min(axis=0)).max())
        half_L = max(80.0, span * 0.8 + 40.0)

        chain_data = os.path.join(ced_dir, f"iso_chain_{c}.data")
        new_lines = list(tpl_lines)
        # Update box bounds to huge non-interacting box
        for li in range(min(30, len(new_lines))):
            if "xlo xhi" in new_lines[li]:
                new_lines[li] = f"{-half_L:.4f} {half_L:.4f} xlo xhi\n"
            elif "ylo yhi" in new_lines[li]:
                new_lines[li] = f"{-half_L:.4f} {half_L:.4f} ylo yhi\n"
            elif "zlo zhi" in new_lines[li]:
                new_lines[li] = f"{-half_L:.4f} {half_L:.4f} zlo zhi\n"
        # Replace coordinates in Atoms section
        for k in range(n_per):
            p = new_lines[atoms_start + k].split()
            x, y, z = c_xyz[k]
            new_lines[atoms_start + k] = f"{p[0]} {p[1]} {p[2]} {p[3]} {x:.6f} {y:.6f} {z:.6f}\n"
        with open(chain_data, "w", encoding="utf-8") as fout:
            fout.writelines(new_lines)

        in_iso = os.path.join(ced_dir, f"in.iso_{c}")
        with open(in_iso, "w", encoding="utf-8") as fin:
            fin.write(
                f"units real\natom_style full\nboundary f f f\n"
                f"pair_style lj/class2/coul/cut 90.0\n"
                f"pair_modify mix sixthpower\n"
                f"bond_style class2\nangle_style class2\ndihedral_style class2\nimproper_style class2\n"
                f"special_bonds lj/coul 0.0 0.0 1.0\n"
                f"read_data {chain_data}\n"
                f"thermo_style custom step pe\nthermo 1\nrun 0\n"
            )
        proc = run_cmd([LMP_GPU_BIN, "-in", in_iso, "-log", "none"], cwd=ced_dir)
        e_iso = None
        for ln in proc.stdout.splitlines():
            p = ln.split()
            if len(p) == 2 and p[0] == "0":
                e_iso = float(p[1])
        if e_iso is None:
            raise RuntimeError(f"Failed to parse isolated chain PE for chain {c}")
        sum_e_iso += e_iso

    # E_coh = sum(E_iso) - E_box (kcal/mol); convert kcal/mol / A^3 -> J/cm^3:
    # 1 kcal/mol = 4184 / 6.02214076e23 J; 1 A^3 = 1e-24 cm^3 => factor = 6947.695 J/cm^3 per (kcal/mol / A^3)
    e_coh_kcal = sum_e_iso - pe_box_kcal
    ced_j_cm3 = (e_coh_kcal / vol_box_A3) * 6947.695
    return float(ced_j_cm3)


def extract_stage4a_3d_features(work_dir: str) -> dict[str, Any]:
    """Compute complete 3D feature vector from Stage 4a 300 K production run."""
    topo_meta = json.load(open(os.path.join(work_dir, "step1_topo/topo_meta.json"), encoding="utf-8"))
    s4a_dir = os.path.join(work_dir, "stage4a_equil")
    prod_dat = os.path.join(s4a_dir, "prod_300K_thermo.dat")
    traj_300k = os.path.join(s4a_dir, "prod_300K_unwrapped.lammpstrj")

    # 1. Thermo averages (T, P, rho, V, PE)
    rows = []
    with open(prod_dat, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            rows.append([float(x) for x in s.split()])
    arr = np.array(rows, dtype=np.float64)
    # Columns: step, T, P, rho, vol, pe, evdwl, ecoul, elong
    T_mean = float(arr[:, 1].mean())
    rho_mean = float(arr[:, 3].mean())
    rho_sd = float(arr[:, 3].std(ddof=1))
    vol_mean = float(arr[:, 4].mean())
    pe_mean = float(arr[:, 5].mean())
    e_nonbond_mean = float((arr[:, 6] + arr[:, 7] + arr[:, 8]).mean())

    # 2. FFV (Bondi analytical + 3D grid probe on last 3 frames)
    n_chains = topo_meta["n_chains"]
    v_vdw_total = n_chains * float(topo_meta["chain_vdw_vol_A3"])
    ffv_bondi = float(1.0 - 1.3 * (v_vdw_total / vol_mean))

    frames = read_lammpstrj_frames(traj_300k)
    atom_zs = topo_meta["atom_atomic_nums"]
    radii = np.array([BONDI_RADII.get(z, 1.70) for z in atom_zs] * n_chains, dtype=np.float64)
    ffv_grid_vals = []
    for coords, _mols, L in frames[-3:]:
        ffv_grid_vals.append(compute_grid_ffv(coords, radii, L, grid_spacing=0.6, probe_r=0.0))
    ffv_grid_mean = float(np.mean(ffv_grid_vals))

    # 3. 3D Chain Rod-Likeness R_3D_rod & Backbone Dihedral Rigidity across all frames & chains
    head_idx = topo_meta["head_idx"]
    tail_idx = topo_meta["tail_idx"]
    contour_A = float(topo_meta["backbone_contour_A"])
    rot_diheds = topo_meta["rot_dihedrals"]

    rod_nprs, ree_lcs, rgs, rg_sqrt_lcs, rg_lcs, ree2s, k2s = [], [], [], [], [], [], []
    dihed_series: dict[tuple[int, int], list[float]] = defaultdict(list)

    for coords, mols, _L in frames:
        for c in range(1, n_chains + 1):
            c_xyz = coords[mols == c]
            rm = compute_single_chain_rod_metrics(c_xyz, head_idx, tail_idx, contour_A)
            rod_nprs.append(rm["rod_npr"])
            ree_lcs.append(rm["ree_over_lc"])
            rgs.append(rm["rg_A"])
            rg_sqrt_lcs.append(rm["rg_over_sqrt_lc"])
            rg_lcs.append(rm["rg_over_lc"])
            ree2s.append(rm["ree_A"] ** 2)
            k2s.append(rm["rel_anisotropy_k2"])
            for d_i, (a0, a1, a2, a3) in enumerate(rot_diheds):
                ang = _dihedral_deg(c_xyz[a0], c_xyz[a1], c_xyz[a2], c_xyz[a3])
                dihed_series[(c, d_i)].append(ang)

    # Circular SD of backbone rotatable dihedrals across 300 K trajectory (lower = more rigid!)
    circ_sds = []
    for vals in dihed_series.values():
        rads = np.deg2rad(vals)
        R = math.hypot(float(np.mean(np.cos(rads))), float(np.mean(np.sin(rads))))
        R = min(max(R, 1e-12), 1.0)
        circ_sds.append(math.degrees(math.sqrt(-2.0 * math.log(R))))
    dihed_rigidity_sd_deg = float(np.mean(circ_sds)) if circ_sds else 0.0

    # Persistence length proxy Lp/Lc = <R_ee^2> / (2 * L_c^2)
    lp_over_lc = float(np.mean(ree2s) / max(2.0 * contour_A * contour_A, 1e-6))

    # 4. Exact Cohesive Energy Density (CED) on final 300 K frame
    last_coords, last_mols, _last_L = frames[-1]
    ced_j_cm3 = compute_exact_ced_j_cm3(work_dir, topo_meta, last_coords, last_mols, pe_mean, vol_mean)
    solubility_param = math.sqrt(max(ced_j_cm3, 0.0))

    return {
        "mol_id": topo_meta["mol_id"],
        "T_300K_mean_K": round(T_mean, 2),
        "rho_300K_g_cm3": round(rho_mean, 4),
        "rho_300K_sd_g_cm3": round(rho_sd, 4),
        "spec_vol_300K_cm3_g": round(1.0 / rho_mean, 5),
        "vol_300K_A3": round(vol_mean, 2),
        "ffv_bondi": round(ffv_bondi, 4),
        "ffv_grid_0A": round(ffv_grid_mean, 4),
        "ced_J_cm3": round(ced_j_cm3, 2),
        "hildebrand_MPa05": round(solubility_param, 3),
        "pe_300K_kcal_mol": round(pe_mean, 2),
        "e_nonbond_300K_kcal_mol": round(e_nonbond_mean, 2),
        # Primary 3D rod-likeness metric for CLTE dual-parameter calibration: Rg / sqrt(Lc)
        "R_3D_rod": round(float(np.mean(rg_sqrt_lcs)), 4),
        "R_3D_rod_sd": round(float(np.std(rg_sqrt_lcs)), 4),
        "R_3D_rod_definition": "Rg/sqrt(Lc)",
        "R_3D_rg_over_lc": round(float(np.mean(rg_lcs)), 4),
        "backbone_contour_A": round(contour_A, 3),
        # Historical NPR rod-likeness (retained for archive comparison only)
        "R_3D_rod_npr": round(float(np.mean(rod_nprs)), 4),
        "R_3D_rod_npr_sd": round(float(np.std(rod_nprs)), 4),
        "R_3D_ree_over_lc": round(float(np.mean(ree_lcs)), 4),
        "R_3D_lp_over_lc": round(lp_over_lc, 4),
        "R_3D_anisotropy_k2": round(float(np.mean(k2s)), 4),
        "rg_300K_mean_A": round(float(np.mean(rgs)), 3),
        "dihedral_fluct_sd_deg": round(dihed_rigidity_sd_deg, 3),
        "n_frames_analyzed": len(frames),
    }


def backfill_stage4a_rod_features(work_dir: str) -> dict[str, Any]:
    """Zero-MD-cost offline backfill of R_3D_rod = Rg/sqrt(Lc) and R_3D_rg_over_lc on completed Stage 4a."""
    topo_meta = json.load(open(os.path.join(work_dir, "step1_topo/topo_meta.json"), encoding="utf-8"))
    s4a_dir = os.path.join(work_dir, "stage4a_equil")
    s4a_json = os.path.join(s4a_dir, "stage4a_features.json")
    traj_300k = os.path.join(s4a_dir, "prod_300K_unwrapped.lammpstrj")

    feats = json.load(open(s4a_json, encoding="utf-8"))
    frames = read_lammpstrj_frames(traj_300k)
    n_chains = int(topo_meta["n_chains"])
    head_idx = int(topo_meta["head_idx"])
    tail_idx = int(topo_meta["tail_idx"])
    contour_A = float(topo_meta["backbone_contour_A"])

    rg_sqrt_lcs, rg_lcs, rgs, rod_nprs = [], [], [], []
    for coords, mols, _L in frames:
        for c in range(1, n_chains + 1):
            c_xyz = coords[mols == c]
            rm = compute_single_chain_rod_metrics(c_xyz, head_idx, tail_idx, contour_A)
            rg_sqrt_lcs.append(rm["rg_over_sqrt_lc"])
            rg_lcs.append(rm["rg_over_lc"])
            rgs.append(rm["rg_A"])
            rod_nprs.append(rm["rod_npr"])

    feats["R_3D_rod"] = round(float(np.mean(rg_sqrt_lcs)), 4)
    feats["R_3D_rod_sd"] = round(float(np.std(rg_sqrt_lcs)), 4)
    feats["R_3D_rod_definition"] = "Rg/sqrt(Lc)"
    feats["R_3D_rg_over_lc"] = round(float(np.mean(rg_lcs)), 4)
    feats["backbone_contour_A"] = round(contour_A, 3)
    feats["rg_300K_mean_A"] = round(float(np.mean(rgs)), 3)
    feats["R_3D_rod_npr"] = round(float(np.mean(rod_nprs)), 4)
    feats["R_3D_rod_npr_sd"] = round(float(np.std(rod_nprs)), 4)
    with open(s4a_json, "w", encoding="utf-8") as f:
        json.dump(feats, f, indent=2)
    return feats


# ---------------------------------------------------------------------------
# 7. Stage 4b: 975 K Melt + Stepwise NPT Cooling (975 -> 250 K) + Robust Tg & CLTE Fit
# ---------------------------------------------------------------------------
def fit_continuous_bilinear_tg(
    T: np.ndarray,
    V: np.ndarray,
    weights: np.ndarray | None = None,
    min_pts: int = 5,
    grid_n: int = 600,
) -> dict[str, Any]:
    """Exact weighted continuous piecewise-linear fit V(T) = v0 + m_g*(T-Tg) for T<=Tg else v0 + m_r*(T-Tg)."""
    order = np.argsort(T)
    T = np.asarray(T, dtype=np.float64)[order]
    V = np.asarray(V, dtype=np.float64)[order]
    W = np.ones_like(T, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[order]
    sw = np.sqrt(np.maximum(W, 1e-18))

    t_grid = np.linspace(T[min_pts], T[-min_pts - 1], grid_n)
    v_wmean = float(np.sum(W * V) / np.sum(W))
    ss_tot_w = float(np.sum(W * (V - v_wmean) ** 2))
    ss_tot_u = float(np.sum((V - V.mean()) ** 2))

    best = None
    for tg in t_grid:
        x_g = np.minimum(T - tg, 0.0)
        x_r = np.maximum(T - tg, 0.0)
        X = np.column_stack([np.ones_like(T), x_g, x_r])
        beta, _, _, _ = np.linalg.lstsq(X * sw[:, None], V * sw, rcond=None)
        v0, m_g, m_r = float(beta[0]), float(beta[1]), float(beta[2])
        if m_r <= m_g or m_g <= 0.0:
            continue
        pred = X @ beta
        wsse = float(np.sum(W * (V - pred) ** 2))
        if best is None or wsse < best["wsse"]:
            sse = float(np.sum((V - pred) ** 2))
            best = {
                "tg_C": float(tg),
                "tg_K": float(tg + 273.15),
                "v0": v0,
                "slope_glass": m_g,
                "slope_rubber": m_r,
                "sse": sse,
                "wsse": wsse,
                "r2": float(1.0 - sse / max(ss_tot_u, 1e-18)),
                "weighted_r2": float(1.0 - wsse / max(ss_tot_w, 1e-18)),
                "pred": pred.tolist(),
            }
    if best is None:
        raise RuntimeError("Bilinear Tg fit failed (no valid m_r > m_g > 0 split found).")
    return best


def fit_robust_wls_bilinear_tg(
    T: np.ndarray,
    V: np.ndarray,
    V_sd: np.ndarray,
    z_thresh: float = 2.2,
    min_pts: int = 5,
    grid_n: int = 600,
) -> dict[str, Any]:
    """LOO-leverage-aware inverse-SD (1/sigma) robust continuous bilinear fit.

    - Base weights w0_i = 1 / sigma_{V,i} downweight noisy high-T plateaus proportionally to SD
      without starving the rubbery branch (which 1/sigma^2 does).
    - Leave-one-out standardized residuals catch high-leverage endpoint glitches automatically
      and smoothly downweight them by (z_thresh / u)^2.
    """
    order = np.argsort(T)
    T_s = np.asarray(T, dtype=np.float64)[order]
    V_s = np.asarray(V, dtype=np.float64)[order]
    S_s = np.maximum(np.asarray(V_sd, dtype=np.float64)[order], 1e-5)
    w0 = 1.0 / S_s
    n = len(T_s)

    loo_z = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        try:
            fi = fit_continuous_bilinear_tg(T_s[mask], V_s[mask], weights=w0[mask], min_pts=max(4, min_pts - 1), grid_n=180)
            tg_i = fi["tg_C"]
            pred_i = fi["v0"] + fi["slope_glass"] * min(T_s[i] - tg_i, 0.0) + fi["slope_rubber"] * max(T_s[i] - tg_i, 0.0)
            loo_z[i] = (V_s[i] - pred_i) / S_s[i]
        except RuntimeError:
            loo_z[i] = 0.0

    scale = max(1.4826 * float(np.median(np.abs(loo_z))), 0.35)
    u = np.abs(loo_z) / scale
    mult = np.where(u > z_thresh, (z_thresh / np.maximum(u, 1e-9)) ** 2, 1.0)
    w_final = w0 * mult

    fit = fit_continuous_bilinear_tg(T_s, V_s, weights=w_final, min_pts=min_pts, grid_n=grid_n)
    fit["weights"] = w_final.tolist()
    fit["weight_mult"] = [round(float(x), 3) for x in mult]
    fit["downweighted_plateaus_K"] = [
        {"T_K": int(round(T_s[i] + 273.15)), "loo_z": round(float(loo_z[i]), 2), "weight_mult": round(float(mult[i]), 3)}
        for i in range(n)
        if mult[i] < 0.999
    ]
    return fit


def fit_hyperbolic_tg(
    T: np.ndarray,
    V: np.ndarray,
    weights: np.ndarray | None = None,
    c_fixed: float = 50.0,
    min_pts: int = 5,
) -> dict[str, Any]:
    """Smooth weighted hyperbolic v(T) = v0 + a*(T-Tg) + b*sqrt((T-Tg)^2 + c^2) cross-check fit."""
    order = np.argsort(T)
    T = np.asarray(T, dtype=np.float64)[order]
    V = np.asarray(V, dtype=np.float64)[order]
    W = np.ones_like(T, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[order]
    sw = np.sqrt(np.maximum(W, 1e-18))
    v_wm = float(np.sum(W * V) / np.sum(W))
    wss_tot = float(np.sum(W * (V - v_wm) ** 2))
    t_grid = np.linspace(T[min_pts], T[-min_pts - 1], 300)
    best = None
    for tg in t_grid:
        dt = T - tg
        X = np.column_stack([np.ones_like(T), dt, np.sqrt(dt * dt + c_fixed * c_fixed)])
        beta, _, _, _ = np.linalg.lstsq(X * sw[:, None], V * sw, rcond=None)
        a, b = float(beta[1]), float(beta[2])
        m_g, m_r = a - b, a + b
        if b <= 0.0 or m_g <= 0.0 or m_r <= m_g:
            continue
        pred = X @ beta
        wsse = float(np.sum(W * (V - pred) ** 2))
        if best is None or wsse < best["wsse"]:
            best = {
                "tg_C": float(tg),
                "width_c_C": float(c_fixed),
                "slope_glass": m_g,
                "slope_rubber": m_r,
                "weighted_r2": float(1.0 - wsse / max(wss_tot, 1e-18)),
                "wsse": wsse,
                "pred": pred.tolist(),
            }
    if best is None:
        return {"tg_C": float("nan"), "width_c_C": float(c_fixed), "weighted_r2": float("nan")}
    return best


def bootstrap_tg_and_clte(
    T: np.ndarray,
    V: np.ndarray,
    V_sd: np.ndarray,
    fit: dict[str, Any],
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, float]:
    """Heteroscedastic residual bootstrap preserving per-plateau sigma_V scaling."""
    rng = np.random.default_rng(seed)
    order = np.argsort(T)
    T_s = np.asarray(T, dtype=np.float64)[order]
    V_s = np.asarray(V, dtype=np.float64)[order]
    S_s = np.maximum(np.asarray(V_sd, dtype=np.float64)[order], 1e-5)
    pred = np.asarray(fit["pred"], dtype=np.float64)
    w_fit = np.asarray(fit.get("weights", 1.0 / S_s), dtype=np.float64)
    z_resid = (V_s - pred) / S_s
    tgs, cltes = [], []
    for _ in range(n_boot):
        V_b = pred + rng.choice(z_resid, size=len(z_resid), replace=True) * S_s
        try:
            fb = fit_continuous_bilinear_tg(T_s, V_b, weights=w_fit, grid_n=250)
            tgs.append(fb["tg_C"])
            v300 = fb["v0"] + fb["slope_glass"] * (26.85 - fb["tg_C"])
            cltes.append((fb["slope_glass"] / v300) / 3.0 * 1e6)
        except Exception:
            pass
    return {
        "tg_boot_sd_C": round(float(np.std(tgs)), 2) if tgs else np.nan,
        "tg_ci68_lo_C": round(float(np.percentile(tgs, 16)), 2) if tgs else np.nan,
        "tg_ci68_hi_C": round(float(np.percentile(tgs, 84)), 2) if tgs else np.nan,
        "clte_boot_sd_ppm": round(float(np.std(cltes)), 2) if cltes else np.nan,
    }


def fit_trilinear_superheat_audit(
    T: np.ndarray,
    V: np.ndarray,
    min_seg: int = 4,
) -> dict[str, Any]:
    """3-segment continuous piecewise linear audit (glass -> rubber -> superheated melt).

    Detects whether a steep high-T superheated expansion regime (m3 >> m2) exists
    above the normal rubbery melt without peeking at experimental Tg.
    """
    order = np.argsort(T)
    T_s = np.asarray(T, dtype=np.float64)[order]
    V_s = np.asarray(V, dtype=np.float64)[order]
    n = len(T_s)
    if n < 3 * min_seg:
        return {"available": False}

    # Baseline 2-segment OLS RSS
    f2 = fit_continuous_bilinear_tg(T_s, V_s, min_pts=min_seg, grid_n=300)
    rss2 = max(float(f2["wsse"]), 1e-18)
    bic2 = n * math.log(rss2 / n) + 4 * math.log(n)

    t1_grid = np.linspace(T_s[min_seg - 1], T_s[n - 2 * min_seg], 55)
    best = None
    for t1 in t1_grid:
        t2_lo = max(float(t1) + 75.0, float(T_s[2 * min_seg - 1]))
        t2_hi = float(T_s[n - min_seg])
        if t2_lo >= t2_hi:
            continue
        t2_grid = np.linspace(t2_lo, t2_hi, 35)
        b1 = np.maximum(T_s - t1, 0.0)
        for t2 in t2_grid:
            b2 = np.maximum(T_s - t2, 0.0)
            X = np.column_stack([np.ones(n), T_s, b1, b2])
            beta, _, _, _ = np.linalg.lstsq(X, V_s, rcond=None)
            if beta[2] <= 0.0 or beta[3] <= 0.0:
                continue
            pred = X @ beta
            rss = float(np.sum((V_s - pred) ** 2))
            if best is None or rss < best["rss"]:
                m1 = float(beta[1])
                m2 = float(beta[1] + beta[2])
                m3 = float(beta[1] + beta[2] + beta[3])
                best = {
                    "t1_C": float(t1),
                    "t2_C": float(t2),
                    "slopes": (m1, m2, m3),
                    "rss": rss,
                }
    if best is None:
        return {"available": False}
    bic3 = n * math.log(max(best["rss"], 1e-18) / n) + 6 * math.log(n)
    m1, m2, m3 = best["slopes"]
    return {
        "available": True,
        "t1_tg_C": round(best["t1_C"], 2),
        "t2_superheat_C": round(best["t2_C"], 2),
        "slope_glass_1e4": round(m1 * 1e4, 3),
        "slope_rubber_1e4": round(m2 * 1e4, 3),
        "slope_superheat_1e4": round(m3 * 1e4, 3),
        "slope_ratio_3_over_2": round(m3 / max(m2, 1e-9), 2),
        "delta_bic_3_minus_2": round(bic3 - bic2, 2),
    }


def resolve_adaptive_t_high(
    work_dir: str,
    t_high: int | None = None,
    ced_threshold_j_cm3: float = 550.0,
    t_high_low_ced: int = 900,
    t_high_high_ced: int = 900,
) -> tuple[int, str]:
    """Resolve Stage 4b melt ceiling T_high.

    Frozen unified Stage 4b v3 protocol: 900 K -> 250 K (25 K step) across all PIs,
    paired with the automatic V(T)/V(300K) <= 1.12 superheat guard that trims any
    nonlinear high-T tail for low-CED systems while preserving rubbery plateaus for
    high-Tg / high-CED rigid systems.
    """
    if t_high is not None:
        return int(t_high), "explicit"
    if t_high_low_ced == t_high_high_ced:
        return int(t_high_high_ced), f"unified_v3_{int(t_high_high_ced)}K"
    s4a_p = os.path.join(work_dir, "stage4a_equil/stage4a_features.json")
    if os.path.exists(s4a_p):
        try:
            f4a = json.load(open(s4a_p, encoding="utf-8"))
            ced = f4a.get("ced_J_cm3")
            if ced is not None:
                if float(ced) >= ced_threshold_j_cm3:
                    return int(t_high_high_ced), f"adaptive_ced_high({float(ced):.1f}>={ced_threshold_j_cm3:.0f})"
                return int(t_high_low_ced), f"adaptive_ced_low({float(ced):.1f}<{ced_threshold_j_cm3:.0f})"
        except Exception:
            pass
    return int(t_high_high_ced), f"default_unified_{int(t_high_high_ced)}K"


def run_stage4b(
    work_dir: str,
    t_high: int | None = None,
    t_low: int = 250,
    dt_step: int = 25,
    ramp_steps: int = 30000,
    eq_steps: int = 40000,
    samp_steps: int = 100000,
    high_t_cutoff_K: int = 500,
    eq_steps_hi: int = 100000,
    samp_steps_hi: int = 200000,
    melt_steps: int = 500000,
    ced_threshold_j_cm3: float = 550.0,
    t_high_low_ced: int = 900,
    t_high_high_ced: int = 900,
    max_v_ratio: float = 1.12,
    s4b_subdir: str = "stage4b_cooling_v3",
    melt_seed: int | None = None,
) -> dict[str, Any]:
    """Run frozen Stage 4b v3: unified 900 K melt (500 ps) + slower stepwise NPT cooling.

    Stage 4b v3 frozen protocol:
      - Unified T_high = 900 K -> 250 K (25 K step) + automatic V(T)/V(300K) <= 1.12 guard.
      - Transition/rubbery zone (T >= 500 K): 30 ps ramp + 100 ps equil + 200 ps sampling.
      - Deep glassy zone (T < 500 K): 30 ps ramp + 40 ps equil + 100 ps sampling.
      - V(T) LOO-Robust 1/sigma bilinear is the sole primary Tg estimator; evdwl/epair/PE
        are logged for diagnostics only and never override V(T).
    """
    t0 = time.time()
    s4a_restart = os.path.join(work_dir, "stage4a_equil/stage4a_300K.restart")
    s4b_dir = os.path.join(work_dir, s4b_subdir)
    os.makedirs(s4b_dir, exist_ok=True)

    t_high_eff, t_high_reason = resolve_adaptive_t_high(
        work_dir,
        t_high=t_high,
        ced_threshold_j_cm3=ced_threshold_j_cm3,
        t_high_low_ced=t_high_low_ced,
        t_high_high_ced=t_high_high_ced,
    )

    in_script = os.path.join(s4b_dir, "in.stage4b_cooling_pcff")
    log_file = os.path.join(s4b_dir, "log.stage4b_cooling_pcff")

    temps = list(range(t_high_eff, t_low - 1, -dt_step))
    lines = [
        f"# Stage 4b v3 — {t_high_eff} K Melt ({melt_steps//1000} ps, {t_high_reason}) + Slow NPT Cooling ({t_high_eff} K -> {t_low} K, dT={dt_step} K)",
        f"read_restart    {s4a_restart}",
        "pair_style      lj/class2/coul/long 10.0",
        "pair_modify     mix sixthpower tail yes",
        "kspace_style    pppm 1.0e-4",
        "special_bonds   lj/coul 0.0 0.0 1.0",
        "neighbor        2.0 bin",
        "neigh_modify    every 1 delay 0 check yes",
        "timestep        1.0",
        "restart         200000 cool_ckpt.a cool_ckpt.b",
        "thermo_style    custom step time temp press density vol pe evdwl epair etotal lx",
        "thermo          5000",
        "thermo_modify   flush yes",
        "",
        "variable        myT equal temp",
        "variable        myP equal press",
        "variable        myRho equal density",
        "variable        myVsp equal 1.0/density",
        "variable        myPE equal pe",
        "variable        myLx equal lx",
        "variable        myEvdw equal evdwl",
        "variable        myEpair equal epair",
        "",
        f"# Heat 300 K -> {t_high_eff} K (100 ps) + Melt Equilibration ({melt_steps // 1000} ps)",
        f'print "=== S4B_MELT: Heat to {t_high_eff} K ==="',
        f"fix             fm1 all npt temp 300.0 {t_high_eff:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2",
        "run             100000",
        "unfix           fm1",
    ]
    if melt_seed is not None:
        lines.append(f"velocity        all create {t_high_eff:.1f} {int(melt_seed)} mom yes rot yes dist gaussian")
    lines.extend([
        f'print "=== S4B_MELT: Equil at {t_high_eff} K ==="',
        f"fix             fm2 all npt temp {t_high_eff:.1f} {t_high_eff:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2",
        f"run             {melt_steps}",
        "unfix           fm2",
        f"write_restart   {os.path.join(s4b_dir, f'melt_{t_high_eff}K.restart')}",
        "",
    ])

    for idx, T in enumerate(temps):
        sfile = os.path.join(s4b_dir, f"sample_T{T:04d}K.dat")
        cur_eq = eq_steps_hi if T >= high_t_cutoff_K else eq_steps
        cur_samp = samp_steps_hi if T >= high_t_cutoff_K else samp_steps
        lines.append(f"# === Plateau {idx+1:02d}/{len(temps)}: T = {T} K ({T-273.15:.2f} C) [{cur_eq//1000}+{cur_samp//1000} ps] ===")
        lines.append(f'print "=== COOLING PLATEAU T = {T} K ==="')
        if idx > 0:
            T_prev = temps[idx - 1]
            lines.append(f"fix             fc_ramp all npt temp {T_prev:.1f} {T:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2")
            lines.append(f"run             {ramp_steps}")
            lines.append("unfix           fc_ramp")
        lines.append(f"fix             fc_eq all npt temp {T:.1f} {T:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2")
        lines.append(f"run             {cur_eq}")
        lines.append(f"fix             fsamp all ave/time 1 1 500 v_myT v_myP v_myRho v_myVsp v_myPE v_myLx v_myEvdw v_myEpair file {sfile}")
        lines.append(f"run             {cur_samp}")
        lines.append("unfix           fsamp")
        lines.append("unfix           fc_eq")
        if T == 300:
            lines.append(f"write_restart   {os.path.join(s4b_dir, 'cooled_300K.restart')}")
        lines.append("")

    lines.append('print "=== STAGE 4B COOLING COMPLETE ==="')
    with open(in_script, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    run_cmd(
        [MPIRUN_BIN, "-np", "4", LMP_GPU_BIN, "-sf", "gpu", "-pk", "gpu", "1", "-in", in_script, "-log", log_file],
        cwd=s4b_dir,
        log_path=os.path.join(s4b_dir, "stdout_stage4b.log"),
    )

    res = analyze_stage4b(work_dir, temps, s4b_subdir=s4b_subdir, max_v_ratio=max_v_ratio)
    res["protocol_version"] = "stage4b_v3"
    res["t_high_K"] = t_high_eff
    res["t_high_selection"] = t_high_reason
    res["melt_seed"] = melt_seed
    res["cooling_schedule_ps"] = {
        "melt": melt_steps // 1000,
        "ramp": ramp_steps // 1000,
        "hi_cutoff_K": high_t_cutoff_K,
        "hi_eq_samp": [eq_steps_hi // 1000, samp_steps_hi // 1000],
        "lo_eq_samp": [eq_steps // 1000, samp_steps // 1000],
    }
    res["stage4b_wall_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(s4b_dir, "stage4b_result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def _load_stage4b_plateaus_df(
    work_dir: str,
    s4b_dir: str,
    temps: list[int] | None = None,
) -> pd.DataFrame:
    """Parse sample_T*K.dat (7-col legacy or 9-col v3 with Evdw/Epair) into a plateau DataFrame."""
    if temps is None:
        files = sorted(f for f in os.listdir(s4b_dir) if f.startswith("sample_T") and f.endswith("K.dat"))
        temps = sorted([int(f[8:12]) for f in files], reverse=True)

    rows = []
    for T in temps:
        sfile = os.path.join(s4b_dir, f"sample_T{T:04d}K.dat")
        if not os.path.exists(sfile):
            continue
        vals = []
        with open(sfile, "r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                vals.append([float(x) for x in s.split()])
        if len(vals) < 6:
            continue
        a = np.array(vals, dtype=np.float64)
        half = len(a) // 2
        v_mean = float(a[:, 4].mean())
        v_sd = float(a[:, 4].std(ddof=1))
        v_drift = float(a[half:, 4].mean() - a[:half, 4].mean()) if half >= 3 else 0.0
        rec = {
            "T_set_K": T,
            "T_actual_K": float(a[:, 1].mean()),
            "T_actual_C": float(a[:, 1].mean() - 273.15),
            "Press_Mean_atm": float(a[:, 2].mean()),
            "Density_Mean_g_cm3": float(a[:, 3].mean()),
            "Density_SD_g_cm3": float(a[:, 3].std(ddof=1)),
            "SpecVol_Mean_cm3_g": v_mean,
            "SpecVol_SD_cm3_g": v_sd,
            "PE_Mean_kcal_mol": float(a[:, 5].mean()),
            "PE_SD_kcal_mol": float(a[:, 5].std(ddof=1)),
            "Lx_Mean_A": float(a[:, 6].mean()),
            "V_Drift_2nd_Minus_1st": v_drift,
            "V_Drift_Z": v_drift / max(v_sd, 1e-6),
            "N_Samples": len(a),
        }
        if a.shape[1] >= 9:
            rec["Evdw_Mean_kcal_mol"] = float(a[:, 7].mean())
            rec["Evdw_SD_kcal_mol"] = float(a[:, 7].std(ddof=1))
            rec["Epair_Mean_kcal_mol"] = float(a[:, 8].mean())
            rec["Epair_SD_kcal_mol"] = float(a[:, 8].std(ddof=1))
        rows.append(rec)

    vt_df = pd.DataFrame(rows).sort_values("T_actual_C").reset_index(drop=True)

    # Reference V(300 K) for physical expansion ratio V(T)/V(300 K)
    v_ref_300 = None
    row_300 = vt_df[vt_df["T_set_K"] == 300]
    if len(row_300):
        v_ref_300 = float(row_300["SpecVol_Mean_cm3_g"].iloc[0])
    else:
        s4a_p = os.path.join(work_dir, "stage4a_equil/stage4a_features.json")
        if os.path.exists(s4a_p):
            v_ref_300 = json.load(open(s4a_p, encoding="utf-8")).get("spec_vol_300K_cm3_g")
    if v_ref_300 is None:
        v_ref_300 = float(vt_df["SpecVol_Mean_cm3_g"].iloc[0])
    vt_df["V_Ratio_300K"] = vt_df["SpecVol_Mean_cm3_g"] / float(v_ref_300)
    return vt_df


def _analyze_vt_dataframe(
    vt_df: pd.DataFrame,
    mol_id: str,
    max_v_ratio: float = 1.12,
    min_kept_plateaus: int = 15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Core v3 Stage 4b analysis: superheat guard + multi-channel V/PE/Evdw/Epair fits + drift QC."""
    vt_df = vt_df.sort_values("T_actual_C").reset_index(drop=True)
    T_all = vt_df["T_actual_C"].to_numpy()
    V_all = vt_df["SpecVol_Mean_cm3_g"].to_numpy()
    V_sd_all = vt_df["SpecVol_SD_cm3_g"].to_numpy()

    # Physics-based non-cavitating superheat guard: keep contiguous lower branch where V/V(300K) <= max_v_ratio
    keep_mask = vt_df["V_Ratio_300K"].to_numpy() <= max_v_ratio
    if int(keep_mask.sum()) < min_kept_plateaus:
        keep_mask = np.ones(len(vt_df), dtype=bool)
    # Enforce monotonic cutoff from high-T end (trim contiguous superheated high-T tail only)
    trim_mask = np.zeros(len(vt_df), dtype=bool)
    for idx in range(len(vt_df) - 1, -1, -1):
        if not keep_mask[idx] and int((~trim_mask).sum()) > min_kept_plateaus:
            trim_mask[idx] = True
        else:
            break
    vt_df["Superheat_Trimmed"] = trim_mask
    fit_df = vt_df[~trim_mask].reset_index(drop=True)
    trimmed_temps_K = [int(x) for x in vt_df.loc[trim_mask, "T_set_K"].tolist()]

    T = fit_df["T_actual_C"].to_numpy()
    V = fit_df["SpecVol_Mean_cm3_g"].to_numpy()
    V_sd = fit_df["SpecVol_SD_cm3_g"].to_numpy()

    fit = fit_robust_wls_bilinear_tg(T, V, V_sd)
    fit_ols = fit_continuous_bilinear_tg(T, V)
    fit_hyp = fit_hyperbolic_tg(T, V, weights=np.asarray(fit["weights"], dtype=np.float64), c_fixed=50.0)
    boot = bootstrap_tg_and_clte(T, V, V_sd, fit)
    try:
        fit_nohi = fit_robust_wls_bilinear_tg(T[:-1], V[:-1], V_sd[:-1], grid_n=300)
    except RuntimeError:
        fit_nohi = fit
    try:
        fit_nolo = fit_robust_wls_bilinear_tg(T[1:], V[1:], V_sd[1:], grid_n=300)
    except RuntimeError:
        fit_nolo = fit

    # Full-range untrimmed fit for transparent audit
    fit_full = fit_robust_wls_bilinear_tg(T_all, V_all, V_sd_all, grid_n=400) if len(trimmed_temps_K) > 0 else fit
    tri_audit = fit_trilinear_superheat_audit(T_all, V_all)

    # Multi-channel energy cross-checks over the same non-superheated window
    def _safe_bilinear(t_arr: np.ndarray, y_arr: np.ndarray) -> dict[str, Any] | None:
        try:
            return fit_continuous_bilinear_tg(t_arr, y_arr, grid_n=400)
        except RuntimeError:
            return None

    fit_pe = _safe_bilinear(T, fit_df["PE_Mean_kcal_mol"].to_numpy())
    fit_evdw = None
    fit_epair = None
    if "Evdw_Mean_kcal_mol" in fit_df.columns and fit_df["Evdw_Mean_kcal_mol"].notna().all():
        fit_evdw = _safe_bilinear(T, fit_df["Evdw_Mean_kcal_mol"].to_numpy())
    if "Epair_Mean_kcal_mol" in fit_df.columns and fit_df["Epair_Mean_kcal_mol"].notna().all():
        fit_epair = _safe_bilinear(T, fit_df["Epair_Mean_kcal_mol"].to_numpy())

    # Within-plateau drift QC in rubbery/melt zone (T >= 650 K)
    hi_df = fit_df[fit_df["T_set_K"] >= 650]
    if len(hi_df) > 0 and "V_Drift_Z" in hi_df.columns:
        med_drift_z = float(hi_df["V_Drift_Z"].median())
        n_neg_drift = int((hi_df["V_Drift_Z"] < -0.25).sum())
        n_hi = int(len(hi_df))
    else:
        med_drift_z, n_neg_drift, n_hi = 0.0, 0, 0

    # Glassy isotropic CLTE (ppm/K): (1/3) * (1/V_ref) * (dV/dT)_glass * 1e6
    row_300 = vt_df[vt_df["T_set_K"] == 300]
    v_300 = float(row_300["SpecVol_Mean_cm3_g"].iloc[0]) if len(row_300) else float(fit["v0"] + fit["slope_glass"] * (26.85 - fit["tg_C"]))
    rho_cool_300 = float(row_300["Density_Mean_g_cm3"].iloc[0]) if len(row_300) else float(1.0 / v_300)
    clte_md_iso_bilinear = (fit["slope_glass"] / v_300) / 3.0 * 1e6
    clte_md_iso_hyp = (fit_hyp["slope_glass"] / v_300) / 3.0 * 1e6 if "slope_glass" in fit_hyp else float("nan")

    # Direct inverse-SD weighted linear fit over glassy window [250 K, min(475 K, Tg_K - 80 K)]
    t_hi_glass_C = min(200.0, fit["tg_C"] - 80.0)
    gmask = (vt_df["T_actual_C"] >= -25.0) & (vt_df["T_actual_C"] <= t_hi_glass_C)
    if gmask.sum() >= 4:
        slope_lin, _ = np.polyfit(
            vt_df.loc[gmask, "T_actual_C"],
            vt_df.loc[gmask, "SpecVol_Mean_cm3_g"],
            1,
            w=1.0 / np.maximum(vt_df.loc[gmask, "SpecVol_SD_cm3_g"].to_numpy(), 1e-5),
        )
        clte_md_iso_window = float((slope_lin / v_300) / 3.0 * 1e6)
    else:
        clte_md_iso_window = clte_md_iso_bilinear

    # Assemble physics-based QC flags
    max_swing = max(abs(fit_nohi["tg_C"] - fit["tg_C"]), abs(fit_nolo["tg_C"] - fit["tg_C"]))
    qc_flags = []
    if len(trimmed_temps_K) > 0:
        qc_flags.append(f"SUPERHEAT_TAIL_TRIMMED({len(trimmed_temps_K)}pts>{max_v_ratio:.2f})")
    if n_hi >= 4 and med_drift_z < -0.30:
        qc_flags.append(f"HIGH_T_NEGATIVE_DRIFT(med_z={med_drift_z:.2f})")
    if fit_pe is not None and abs(fit["tg_C"] - fit_pe["tg_C"]) > 65.0:
        qc_flags.append(f"V_PE_DISAGREE({abs(fit['tg_C'] - fit_pe['tg_C']):.0f}C)")
    if not math.isnan(boot["tg_boot_sd_C"]) and boot["tg_boot_sd_C"] > 35.0:
        qc_flags.append(f"HIGH_BOOT_SD({boot['tg_boot_sd_C']:.0f}C)")
    if max_swing > 35.0:
        qc_flags.append(f"HIGH_ENDPOINT_SWING({max_swing:.0f}C)")
    if fit["slope_rubber"] / max(fit["slope_glass"], 1e-9) < 1.35:
        qc_flags.append("WEAK_SLOPE_CONTRAST")
    if not qc_flags:
        qc_flags = ["PASS"]

    res = {
        "mol_id": mol_id,
        "fit_method": "superheat_guarded_robust_bilinear_v3",
        "max_v_ratio_guard": max_v_ratio,
        "md_tg_C": round(fit["tg_C"], 2),
        "md_tg_K": round(fit["tg_K"], 2),
        "md_tg_ols_C": round(fit_ols["tg_C"], 2),
        "md_tg_hyperbolic_C": round(fit_hyp["tg_C"], 2) if not math.isnan(fit_hyp["tg_C"]) else None,
        "md_tg_full_untrimmed_C": round(fit_full["tg_C"], 2),
        "md_tg_pe_C": round(fit_pe["tg_C"], 2) if fit_pe is not None else None,
        "md_tg_evdw_C": round(fit_evdw["tg_C"], 2) if fit_evdw is not None else None,
        "md_tg_epair_C": round(fit_epair["tg_C"], 2) if fit_epair is not None else None,
        "md_tg_boot_sd_C": boot["tg_boot_sd_C"],
        "md_tg_ci68_C": [boot["tg_ci68_lo_C"], boot["tg_ci68_hi_C"]],
        "endpoint_swing_drop_hi_C": round(fit_nohi["tg_C"] - fit["tg_C"], 2),
        "endpoint_swing_drop_lo_C": round(fit_nolo["tg_C"] - fit["tg_C"], 2),
        "max_endpoint_swing_C": round(max_swing, 2),
        "bilinear_r2": round(fit["r2"], 5),
        "bilinear_weighted_r2": round(fit["weighted_r2"], 5),
        "hyperbolic_weighted_r2": round(fit_hyp["weighted_r2"], 5) if not math.isnan(fit_hyp["weighted_r2"]) else None,
        "downweighted_plateaus_K": fit["downweighted_plateaus_K"],
        "superheat_trimmed_plateaus_K": trimmed_temps_K,
        "t_fit_max_K": round(float(fit_df["T_actual_K"].max()), 1),
        "v_ratio_max_raw": round(float(vt_df["V_Ratio_300K"].max()), 4),
        "v_ratio_max_fit": round(float(fit_df["V_Ratio_300K"].max()), 4),
        "trilinear_audit": tri_audit,
        "drift_qc_hi650K": {
            "median_v_drift_z": round(med_drift_z, 3),
            "n_neg_drift_gt025sd": n_neg_drift,
            "n_hi_plateaus": n_hi,
        },
        "qc_flags": qc_flags,
        "clte_md_iso_bilinear_ppm": round(clte_md_iso_bilinear, 2),
        "clte_md_iso_hyperbolic_ppm": round(clte_md_iso_hyp, 2) if not math.isnan(clte_md_iso_hyp) else None,
        "clte_md_iso_window_ppm": round(clte_md_iso_window, 2),
        "clte_boot_sd_ppm": boot["clte_boot_sd_ppm"],
        "alpha_V_glass_1e4_K": round((fit["slope_glass"] / v_300) * 1e4, 4),
        "alpha_V_rubber_1e4_K": round((fit["slope_rubber"] / fit["v0"]) * 1e4, 4),
        "rho_cooled_300K_g_cm3": round(rho_cool_300, 4),
        "n_plateaus_total": len(vt_df),
        "n_plateaus": len(fit_df),
    }
    return vt_df, res


def analyze_stage4b(
    work_dir: str,
    temps: list[int] | None = None,
    s4b_subdir: str = "stage4b_cooling",
    max_v_ratio: float = 1.12,
) -> dict[str, Any]:
    """Aggregate cooling plateaus and extract superheat-guarded robust MD-Tg, multi-channel QC, and CLTE_MD_iso."""
    topo_meta = json.load(open(os.path.join(work_dir, "step1_topo/topo_meta.json"), encoding="utf-8"))
    s4b_dir = os.path.join(work_dir, s4b_subdir)
    vt_df = _load_stage4b_plateaus_df(work_dir, s4b_dir, temps=temps)
    vt_df, res = _analyze_vt_dataframe(vt_df, mol_id=topo_meta["mol_id"], max_v_ratio=max_v_ratio)
    vt_df.to_csv(os.path.join(s4b_dir, "cooling_vt_data.csv"), index=False, encoding="utf-8-sig")
    return res


def analyze_stage4b_ensemble(
    work_dir: str,
    s4b_subdirs: list[str],
    out_subdir: str = "stage4b_ensemble",
    max_v_ratio: float = 1.12,
) -> dict[str, Any]:
    """Average V(T), PE(T), Evdw(T), Epair(T) across multiple independent Stage 4b cooling replicas."""
    topo_meta = json.load(open(os.path.join(work_dir, "step1_topo/topo_meta.json"), encoding="utf-8"))
    dfs = []
    for sd in s4b_subdirs:
        df_i = _load_stage4b_plateaus_df(work_dir, os.path.join(work_dir, sd))
        df_i["replica"] = sd
        dfs.append(df_i)
    cat = pd.concat(dfs, ignore_index=True)
    agg_rows = []
    has_evdw = "Evdw_Mean_kcal_mol" in cat.columns and cat["Evdw_Mean_kcal_mol"].notna().all()
    for t_set, g in cat.groupby("T_set_K"):
        n_rep = len(g)
        v_mean = float(g["SpecVol_Mean_cm3_g"].mean())
        v_sd_within = float(np.sqrt(np.mean(g["SpecVol_SD_cm3_g"].to_numpy() ** 2) / max(n_rep, 1)))
        v_sd_between = float(g["SpecVol_Mean_cm3_g"].std(ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else 0.0
        v_sd_eff = math.sqrt(v_sd_within ** 2 + v_sd_between ** 2)
        rec = {
            "T_set_K": int(t_set),
            "T_actual_K": float(g["T_actual_K"].mean()),
            "T_actual_C": float(g["T_actual_C"].mean()),
            "Press_Mean_atm": float(g["Press_Mean_atm"].mean()),
            "Density_Mean_g_cm3": float(g["Density_Mean_g_cm3"].mean()),
            "Density_SD_g_cm3": float(g["Density_Mean_g_cm3"].std(ddof=1)) if n_rep > 1 else float(g["Density_SD_g_cm3"].iloc[0]),
            "SpecVol_Mean_cm3_g": v_mean,
            "SpecVol_SD_cm3_g": v_sd_eff,
            "PE_Mean_kcal_mol": float(g["PE_Mean_kcal_mol"].mean()),
            "PE_SD_kcal_mol": float(g["PE_Mean_kcal_mol"].std(ddof=1)) if n_rep > 1 else float(g["PE_SD_kcal_mol"].iloc[0]),
            "Lx_Mean_A": float(g["Lx_Mean_A"].mean()),
            "V_Drift_2nd_Minus_1st": float(g["V_Drift_2nd_Minus_1st"].mean()),
            "V_Drift_Z": float(g["V_Drift_Z"].mean()),
            "N_Replicas": n_rep,
        }
        if has_evdw:
            rec["Evdw_Mean_kcal_mol"] = float(g["Evdw_Mean_kcal_mol"].mean())
            rec["Epair_Mean_kcal_mol"] = float(g["Epair_Mean_kcal_mol"].mean())
        agg_rows.append(rec)
    ens_df = pd.DataFrame(agg_rows).sort_values("T_actual_C").reset_index(drop=True)
    row_300 = ens_df[ens_df["T_set_K"] == 300]
    v_ref_300 = float(row_300["SpecVol_Mean_cm3_g"].iloc[0]) if len(row_300) else float(ens_df["SpecVol_Mean_cm3_g"].iloc[0])
    ens_df["V_Ratio_300K"] = ens_df["SpecVol_Mean_cm3_g"] / v_ref_300

    out_dir = os.path.join(work_dir, out_subdir)
    os.makedirs(out_dir, exist_ok=True)
    ens_df, res = _analyze_vt_dataframe(ens_df, mol_id=topo_meta["mol_id"], max_v_ratio=max_v_ratio)
    res["ensemble_replicas"] = list(s4b_subdirs)
    ens_df.to_csv(os.path.join(out_dir, "cooling_vt_data_ensemble.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_dir, "stage4b_ensemble_result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="General Automated PCFF MD Pipeline for Polyimides")
    ap.add_argument("--mode", choices=["topo", "stage4a", "backfill_rod", "stage4b", "reanalyze_stage4b", "reanalyze_ensemble", "full", "dryrun_anchors", "repatch_anchors"], required=True)
    ap.add_argument("--mol-id", default="ANC_01")
    ap.add_argument("--psmiles", default="")
    ap.add_argument("--work-dir", default="/home/hanyi/HJF/PI_ClosedLoop/md_runs")
    ap.add_argument("--anchors-csv", default="/home/hanyi/HJF/PI_ClosedLoop/data/phase1_anchors_12.csv")
    ap.add_argument("--dp", type=int, default=8)
    ap.add_argument("--target-atoms", type=int, default=3800)
    ap.add_argument("--n-chains", type=int, default=None)
    ap.add_argument("--t-high", type=int, default=None, help="Override Stage 4b melt T_high (K); default unified v3 900 K")
    ap.add_argument("--s4b-subdir", default="stage4b_cooling_v3", help="Subdirectory under work_dir/<mol_id> for Stage 4b run/analysis")
    ap.add_argument("--s4b-subdirs", nargs="+", default=None, help="Replica subdirs for --mode reanalyze_ensemble")
    ap.add_argument("--melt-seed", type=int, default=None, help="Optional velocity re-seed at T_high melt for independent cooling replicas")
    ap.add_argument("--max-v-ratio", type=float, default=1.12, help="Superheat expansion guard V(T)/V(300K) threshold")
    args = ap.parse_args()

    if args.mode == "repatch_anchors":
        df = pd.read_csv(args.anchors_csv)
        reports = []
        for _, r in df.iterrows():
            aid = str(r["anchor_id"])
            topo_dir = os.path.join(args.work_dir, aid, "step1_topo")
            raw_data = os.path.join(topo_dir, f"{aid}_pcff.data")
            patched_data = os.path.join(topo_dir, f"{aid}_pcff_patched.data")
            pa = patch_and_audit_pcff_data(raw_data, patched_data)
            patch_and_audit_pcff_data(
                os.path.join(topo_dir, f"{aid}_chain1.data"),
                os.path.join(topo_dir, f"{aid}_chain1_patched.data"),
            )
            # Re-run GPU LAMMPS 500-step CG minimization sanity check
            sanity_in = os.path.join(topo_dir, "in.sanity_pcff")
            sanity_log = os.path.join(topo_dir, "log.sanity_pcff")
            proc = run_cmd(
                [MPIRUN_BIN, "-np", "4", LMP_GPU_BIN, "-sf", "gpu", "-pk", "gpu", "1", "binsize", "6.0", "-in", sanity_in, "-log", sanity_log],
                cwd=topo_dir,
            )
            pe_min = None
            for ln in proc.stdout.splitlines():
                p = ln.split()
                if len(p) == 10 and p[0].isdigit():
                    pe_min = float(p[1])
            meta_p = os.path.join(topo_dir, "topo_meta.json")
            meta = json.load(open(meta_p, encoding="utf-8"))
            meta["patch_audit"] = pa
            meta["sanity_pe_min_kcal"] = round(pe_min, 2) if pe_min is not None else None
            with open(meta_p, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            zb, za, zd, zi = (
                len(pa["unpatched_zero_bonds"]),
                len(pa["unpatched_zero_angles"]),
                len(pa["unpatched_zero_dihedrals"]),
                len(pa["unpatched_zero_sp2_impropers"]),
            )
            print(
                f"  {aid} ({r['short_name']:<22s}) | {meta['n_chains']:2d}xDP={meta['dp']}={meta['total_atoms']:4d} atoms | "
                f"patched={pa['n_patched']:2d} | unpatched(B/A/D/I)={zb}/{za}/{zd}/{zi} | PE_min={pe_min:10.2f}"
            )
            if zb + za + zd + zi > 0:
                print("    REMAINING:", pa["unpatched_zero_bonds"], pa["unpatched_zero_angles"], pa["unpatched_zero_dihedrals"], pa["unpatched_zero_sp2_impropers"])
            reports.append({
                "anchor_id": aid,
                "short_name": r["short_name"],
                "total_atoms": meta["total_atoms"],
                "n_chains": meta["n_chains"],
                "n_patched": pa["n_patched"],
                "unpatched_B": zb,
                "unpatched_A": za,
                "unpatched_D": zd,
                "unpatched_I": zi,
                "pe_min_kcal": round(pe_min, 2) if pe_min is not None else None,
                "single_rod_npr": meta["single_chain_3d"]["rod_npr"],
            })
        out_json = os.path.join(args.work_dir, "dryrun_12_anchors_audit.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
        print(f"Saved updated 12-anchor audit to {out_json}")
        return

    if args.mode == "dryrun_anchors":
        df = pd.read_csv(args.anchors_csv)
        reports = []
        for _, r in df.iterrows():
            aid = str(r["anchor_id"])
            wdir = os.path.join(args.work_dir, aid)
            print(f"\n=== DRY-RUN TOPO: {aid} ({r['short_name']}) ===")
            try:
                meta = build_pcff_box(
                    mol_id=aid,
                    psmiles=str(r["psmiles"]),
                    work_dir=wdir,
                    dp=args.dp,
                    target_atoms=args.target_atoms,
                    n_chains=args.n_chains,
                    strict_audit=False,
                )
                pa = meta["patch_audit"]
                print(
                    f"  OK | {meta['n_chains']}xDP={meta['dp']} = {meta['total_atoms']} atoms | "
                    f"L0={meta['init_box_L_A']} A | PE_init={meta['sanity_pe_init_kcal']} -> PE_min={meta['sanity_pe_min_kcal']} | "
                    f"patched={pa['n_patched']} | rod_single={meta['single_chain_3d']['rod_npr']:.3f} | "
                    f"t={meta['elapsed_sec']}s"
                )
                if meta["charge_fallbacks"]:
                    print("  [CHARGE FALLBACK]", meta["charge_fallbacks"])
                for k in ("unpatched_zero_bonds", "unpatched_zero_angles", "unpatched_zero_dihedrals", "unpatched_zero_sp2_impropers"):
                    if pa[k]:
                        print(f"  [AUDIT {k}]", pa[k])
                reports.append({
                    "anchor_id": aid,
                    "short_name": r["short_name"],
                    "status": "OK",
                    "total_atoms": meta["total_atoms"],
                    "n_chains": meta["n_chains"],
                    "pe_min": meta["sanity_pe_min_kcal"],
                    "n_patched": pa["n_patched"],
                    "zero_bonds": pa["unpatched_zero_bonds"],
                    "zero_angles": pa["unpatched_zero_angles"],
                    "zero_dihedrals": pa["unpatched_zero_dihedrals"],
                    "zero_sp2_impropers": pa["unpatched_zero_sp2_impropers"],
                    "charge_fallbacks": meta["charge_fallbacks"],
                    "single_rod_npr": meta["single_chain_3d"]["rod_npr"],
                })
            except Exception as e:
                print(f"  FAILED: {e}")
                reports.append({"anchor_id": aid, "short_name": r["short_name"], "status": f"FAIL: {e}"})
        out_json = os.path.join(args.work_dir, "dryrun_12_anchors_audit.json")
        os.makedirs(args.work_dir, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
        print(f"\nSaved 12-anchor dry-run audit to {out_json}")
        return

    wdir = os.path.join(args.work_dir, args.mol_id)
    if args.mode in ("topo", "full"):
        if not args.psmiles:
            df = pd.read_csv(args.anchors_csv)
            args.psmiles = str(df.loc[df["anchor_id"] == args.mol_id, "psmiles"].iloc[0])
        meta = build_pcff_box(args.mol_id, args.psmiles, wdir, dp=args.dp, target_atoms=args.target_atoms, n_chains=args.n_chains)
        print("[TOPO DONE]", json.dumps({k: meta[k] for k in ("mol_id", "total_atoms", "n_chains", "sanity_pe_min_kcal", "elapsed_sec")}, indent=2))
    if args.mode in ("stage4a", "full"):
        f4a = run_stage4a(wdir)
        print("[STAGE 4A DONE]", json.dumps(f4a, indent=2))
    if args.mode == "backfill_rod":
        f4a = backfill_stage4a_rod_features(wdir)
        print("[BACKFILL R_3D_ROD DONE]", json.dumps({
            k: f4a.get(k) for k in ("mol_id", "R_3D_rod", "R_3D_rod_sd", "R_3D_rg_over_lc", "backbone_contour_A", "rg_300K_mean_A", "R_3D_rod_npr")
        }, indent=2))
    if args.mode in ("stage4b", "full"):
        f4b = run_stage4b(
            wdir,
            t_high=args.t_high,
            max_v_ratio=args.max_v_ratio,
            s4b_subdir=args.s4b_subdir,
            melt_seed=args.melt_seed,
        )
        print("[STAGE 4B DONE]", json.dumps(f4b, indent=2))
    if args.mode == "reanalyze_stage4b":
        s4b_dir = os.path.join(wdir, args.s4b_subdir)
        old_p = os.path.join(s4b_dir, "stage4b_result.json")
        old_meta = json.load(open(old_p, encoding="utf-8")) if os.path.exists(old_p) else {}
        f4b = analyze_stage4b(wdir, s4b_subdir=args.s4b_subdir, max_v_ratio=args.max_v_ratio)
        for keep_k in ("stage4b_wall_sec", "protocol_version", "t_high_K", "t_high_selection", "melt_seed", "cooling_schedule_ps"):
            if keep_k in old_meta and keep_k not in f4b:
                f4b[keep_k] = old_meta[keep_k]
        with open(old_p, "w", encoding="utf-8") as f:
            json.dump(f4b, f, indent=2)
        print("[REANALYZE STAGE 4B DONE]", json.dumps(f4b, indent=2))
    if args.mode == "reanalyze_ensemble":
        subdirs = args.s4b_subdirs or ["stage4b_cooling"]
        f4b = analyze_stage4b_ensemble(wdir, subdirs, max_v_ratio=args.max_v_ratio)
        print("[REANALYZE ENSEMBLE DONE]", json.dumps(f4b, indent=2))


if __name__ == "__main__":
    main()
