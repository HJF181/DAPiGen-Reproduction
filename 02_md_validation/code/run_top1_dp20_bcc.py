#!/usr/bin/env python3
"""Run RL_PPO Plan B Top-1 star polyimide under the exact 4-anchor MD standard.

Standard matched 1:1 with ANC_01 / ANC_02 / ANC_06 / ANC_12:
  - System : 10 chains x DP=20 (7,020 atoms for TOP1_PPO)
  - FF     : PCFF (9-6 LJ, Class II) + AM1-BCC (DP=3 -> DP=20 mapped, exact neutrality)
  - Stage4A: 900 K melt + cyclic compression (chunked pppm/gpu) + 300 K NPT (seed=20261127)
  - Stage4B: 900 K -> 250 K stepwise NPT cooling (dT=25 K, max_v_ratio=1.12, stage4b_cooling_v3)
  - Output : /home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/TOP1_PPO/ (isolated; 4 anchors untouched)

Usage:
  python -u run_top1_dp20_bcc.py --mode prepare
  python -u run_top1_dp20_bcc.py --mode run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import pcff_pipeline as pipe  # noqa: E402
import prepare_and_run_dp20_bcc_4anchors as runner  # noqa: E402

TOP1_ID = "TOP1_PPO"
TOP1_META: dict[str, Any] = {
    "anchor_id": TOP1_ID,
    "short_name": "RL_PPO_Top1 (Bicyclo[3.3.0]-bisimide + 3-Cl-2-OH-Biphenyl)",
    "source": "DAPiGen Plan B 100-epoch RL_PPO (generate_epoch_100.csv, episode 2, reward=0.5427)",
    "pi_capped_smiles": "Cc1ccc(-c2ccc(N3C(=O)C4C(=O)N(C)C(=O)C4C3=O)c(Cl)c2O)cc1",
    "dianhydride_smiles": "O=C1OC(=O)C2C(=O)OC(=O)C12",
    "diamine_smiles": "NC1=CC=C(C2=CC=C(N)C(Cl)=C2O)C=C1",
    "psmiles": "*c1ccc(-c2ccc(N3C(=O)C4C(=O)N(*)C(=O)C4C3=O)c(Cl)c2O)cc1",
    "repeat_formula": "(C18H9ClN2O5)_n",
    "capped_formula": "C20H15ClN2O5",
    "qspr_planb_pred": {
        "reward": 0.5427,
        "transmittance_400_pct": 82.58,
        "cte_ppm_K": 5.90,
        "strength_MPa": 122.78,
        "tg_C": 409.26,
        "sa_score": 3.41,
    },
}


def register_top1_official_pcff_patches() -> None:
    """Register official pcff.frc auto-equivalence / analogue terms for Ar-Cl and fused bis-imide.

    Leaves pcff_pipeline.py and prepare_and_run_dp20_bcc_4anchors.py completely unmodified on disk.
    """
    # Element mass for Cl check during AM1-BCC charge injection
    runner.EXPECTED_MASS["Cl"] = 35.453

    # 1. Bond: official pcff.frc #quadratic_bond (cl_ - cp_)
    pipe.BOND_PATCHES[pipe._canon_sig(["cp", "cl"])] = (
        "1.7610   314.0000     0.0000     0.0000",
        "pcff.frc #quadratic_bond cl_-cp_",
    )

    # 2. Angles: official pcff.frc #quadratic_angle (*-cp_-* and *-c_-*)
    pipe.ANGLE_PATCHES[pipe._canon_sig(["cp", "cp", "cl"])] = (
        "120.0000    65.0000     0.0000     0.0000",
        "pcff.frc #quadratic_angle *-cp_-*",
    )
    pipe.ANGLE_PATCHES[pipe._canon_sig(["c_1", "c1", "c_1"])] = (
        "109.5000    60.0000     0.0000     0.0000",
        "pcff.frc #quadratic_angle *-c_-*",
    )

    # 3. Dihedrals: official pcff.frc #torsion_1 (*-cp_-cp_-* -> K2=3.0) and #torsion_3 analogues
    for quartet in (
        ["cp", "cp", "cp", "cl"],
        ["n_2", "cp", "cp", "cl"],
        ["cl", "cp", "cp", "oh"],
    ):
        pipe.DIHEDRAL_PATCHES[pipe._canon_sig(quartet)] = (
            " 0.0000     0.0000     3.0000     0.0000     0.0000     0.0000",
            "pcff.frc #torsion_1 *-cp_-cp_-*",
        )

    pipe.DIHEDRAL_PATCHES[pipe._canon_sig(["n_2", "c_1", "c1", "c_1"])] = (
        " 0.1693     0.0000    -0.0090     0.0000    -0.0687     0.0000",
        "pcff.frc #torsion_3 c-c-c_1-n_2 analogue",
    )
    pipe.DIHEDRAL_PATCHES[pipe._canon_sig(["o_1", "c_1", "c1", "c_1"])] = (
        " 0.0442     0.0000     0.0292     0.0000     0.0562     0.0000",
        "pcff.frc #torsion_3 c-c-c_1-o_1 analogue",
    )
    pipe.DIHEDRAL_PATCHES[pipe._canon_sig(["n", "c_1", "c1", "c_1"])] = (
        " 0.0000     0.0000     0.4500     0.0000     0.0000     0.0000",
        "alicyclic end-imide n-c_1-c1-c1 analogue",
    )

    # 4. Improper: official pcff.frc #wilson_out_of_plane (*-cp_-*-* -> K=10.0)
    pipe.IMPROPER_PATCHES[pipe._canon_improper_sig(["cp", "cp", "cp", "cl"])] = (
        "10.0000     0.0000",
        "pcff.frc #wilson_out_of_plane *-cp_-*-*",
    )


def audit_chain_geometry(sdf_path: str) -> dict[str, Any]:
    """Audit DP=20 single-chain 3D geometry (max bond length and bridgehead cis-fusion)."""
    mol = Chem.MolFromMolFile(sdf_path, removeHs=False)
    if mol is None:
        raise RuntimeError(f"Failed to read {sdf_path}")
    conf = mol.GetConformer()

    max_bl = 0.0
    max_bl_pair = ""
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p1 = conf.GetAtomPosition(i)
        p2 = conf.GetAtomPosition(j)
        d = float(np.linalg.norm([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z]))
        if d > max_bl:
            max_bl = d
            max_bl_pair = f"{mol.GetAtomWithIdx(i).GetSymbol()}-{mol.GetAtomWithIdx(j).GetSymbol()}"

    # Check fused bicyclo[3.3.0] bridgehead H-CH-CH-H dihedral (cis-fused should be ~0 deg, |phi| < 45 deg)
    seen: set[tuple[int, int]] = set()
    bridge_abs_diheds = []
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if (
            a1.GetAtomicNum() == 6
            and a2.GetAtomicNum() == 6
            and a1.IsInRing()
            and a2.IsInRing()
            and a1.GetHybridization() == Chem.HybridizationType.SP3
            and a2.GetHybridization() == Chem.HybridizationType.SP3
        ):
            key = (min(a1.GetIdx(), a2.GetIdx()), max(a1.GetIdx(), a2.GetIdx()))
            if key in seen:
                continue
            seen.add(key)
            h1 = [n.GetIdx() for n in a1.GetNeighbors() if n.GetAtomicNum() == 1]
            h2 = [n.GetIdx() for n in a2.GetNeighbors() if n.GetAtomicNum() == 1]
            if h1 and h2:
                phi = abs(float(rdMolTransforms.GetDihedralDeg(conf, h1[0], a1.GetIdx(), a2.GetIdx(), h2[0])))
                bridge_abs_diheds.append(round(phi, 2))
    n_cis = sum(1 for phi in bridge_abs_diheds if phi < 45.0)
    return {
        "n_atoms": mol.GetNumAtoms(),
        "max_bond_len_A": round(max_bl, 4),
        "max_bond_pair": max_bl_pair,
        "n_bridgehead_matches": len(bridge_abs_diheds),
        "n_cis_matches": n_cis,
        "bridgehead_abs_H_C_C_H_deg_min_max": (
            [min(bridge_abs_diheds), max(bridge_abs_diheds)] if bridge_abs_diheds else []
        ),
    }


def write_top1_status(status: str, extra: dict[str, Any] | None = None) -> None:
    adir = os.path.join(runner.OUT_ROOT, TOP1_ID)
    os.makedirs(adir, exist_ok=True)
    payload: dict[str, Any] = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "molecule": TOP1_META,
        "protocol": {
            "dp": runner.DP,
            "n_chains": runner.N_CHAINS,
            "topo_seed": runner.TOPO_SEED,
            "s4a_seed": runner.S4A_SEED,
            "t_high_K": runner.T_HIGH_K,
            "max_v_ratio": runner.MAX_V_RATIO,
            "s4b_subdir": runner.S4B_SUBDIR,
        },
    }
    if extra:
        payload.update(extra)
    with open(os.path.join(adir, "top1_status.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_prepare() -> dict[str, Any]:
    register_top1_official_pcff_patches()
    os.makedirs(runner.OUT_ROOT, exist_ok=True)
    audit = runner.prepare_one_anchor(TOP1_ID, TOP1_META)

    # Extra geometry verification on DP=20 chain
    adir = os.path.join(runner.OUT_ROOT, TOP1_ID)
    sdf_path = os.path.join(adir, "step1_topo", f"chain_dp{runner.DP}.sdf")
    geom = audit_chain_geometry(sdf_path)
    audit["geom_audit"] = geom
    audit["molecule"] = TOP1_META
    audit_path = os.path.join(adir, "step1_topo", "prep_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    pa = audit["patch_audit"]
    unpatched = (
        len(pa["unpatched_zero_bonds"])
        + len(pa["unpatched_zero_angles"])
        + len(pa["unpatched_zero_dihedrals"])
        + len(pa["unpatched_zero_sp2_impropers"])
    )
    runner.log(
        f"[{TOP1_ID}] GEOM AUDIT: atoms={geom['n_atoms']} max_bond={geom['max_bond_len_A']} A "
        f"({geom['max_bond_pair']}) | bridgehead cis={geom['n_cis_matches']}/{geom['n_bridgehead_matches']} "
        f"| unpatched_zeros={unpatched}"
    )
    if unpatched != 0:
        raise RuntimeError(f"[{TOP1_ID}] Unpatched zero terms remain: {pa}")
    if geom["max_bond_len_A"] > 2.05:
        raise RuntimeError(f"[{TOP1_ID}] Abnormal bond length in DP=20 chain: {geom}")

    write_top1_status("PREPARED", {"prep_audit_sha256": sha256_file(audit_path), "geom_audit": geom})
    return audit


def run_md() -> None:
    register_top1_official_pcff_patches()
    runner.verify_stage4a_template_patched()

    adir = os.path.join(runner.OUT_ROOT, TOP1_ID)
    audit_path = os.path.join(adir, "step1_topo", "prep_audit.json")
    if not os.path.exists(audit_path):
        raise RuntimeError(f"Must run --mode prepare first; missing {audit_path}")
    audit = json.load(open(audit_path, "r", encoding="utf-8"))
    if not audit.get("dryrun_ok"):
        raise RuntimeError(f"prep_audit.json dryrun_ok is False: {audit_path}")

    s4a_json = os.path.join(adir, "stage4a_equil", "stage4a_features.json")
    s4b_json = os.path.join(adir, runner.S4B_SUBDIR, "stage4b_result.json")

    try:
        if not os.path.exists(s4a_json):
            write_top1_status("RUNNING_STAGE4A")
            runner.log(f"[{TOP1_ID}] >>> Starting Stage 4A (seed={runner.S4A_SEED}, chunked pppm/gpu)...")
            feats = pipe.run_stage4a(adir, seed=runner.S4A_SEED)
            runner.log(
                f"[{TOP1_ID}] <<< Stage 4A DONE in {feats.get('stage4a_wall_sec')} s | "
                f"rho_300K={feats.get('rho_300K_g_cm3')} | R_3D_rod={feats.get('R_3D_rod')} | "
                f"CED={feats.get('ced_J_cm3')}"
            )
            write_top1_status("STAGE4A_DONE", {"stage4a": feats})
        else:
            feats = json.load(open(s4a_json, "r", encoding="utf-8"))
            runner.log(f"[{TOP1_ID}] Stage 4A already complete. Proceeding to Stage 4B v3.")

        if not os.path.exists(s4b_json):
            write_top1_status("RUNNING_STAGE4B", {"stage4a": feats})
            runner.log(
                f"[{TOP1_ID}] >>> Starting Stage 4B v3 (T_high={runner.T_HIGH_K} K, "
                f"max_v_ratio={runner.MAX_V_RATIO})..."
            )
            res = pipe.run_stage4b(
                adir,
                t_high=runner.T_HIGH_K,
                max_v_ratio=runner.MAX_V_RATIO,
                s4b_subdir=runner.S4B_SUBDIR,
            )
            runner.log(
                f"[{TOP1_ID}] <<< Stage 4B v3 DONE in {res.get('stage4b_wall_sec')} s | "
                f"Tg={res.get('md_tg_C')} C | CLTE_iso={res.get('clte_md_iso_bilinear_ppm')} ppm/K | "
                f"rho_cool={res.get('rho_cooled_300K_g_cm3')}"
            )
            write_top1_status("COMPLETE", {"stage4a": feats, "stage4b": res})
        else:
            res = json.load(open(s4b_json, "r", encoding="utf-8"))
            runner.log(f"[{TOP1_ID}] Stage 4B v3 already complete.")
            write_top1_status("COMPLETE", {"stage4a": feats, "stage4b": res})
    except Exception as exc:
        runner.log(f"[{TOP1_ID}] ERROR during MD run: {exc}")
        runner.log(traceback.format_exc())
        with open(os.path.join(adir, "run_failed.flag"), "w", encoding="utf-8") as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{exc}\n{traceback.format_exc()}\n")
        write_top1_status("FAILED", {"error": str(exc)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prepare", "run"], required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        run_prepare()
    else:
        run_md()


if __name__ == "__main__":
    main()
