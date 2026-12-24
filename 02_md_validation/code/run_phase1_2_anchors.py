#!/usr/bin/env python3
"""Phase 1.2 Resumable Batch Runner for the 12 Gold-Standard Experimental Anchors.

Features:
  - Priority ordering: puts ANC_02 (ultra-rigid rod, CLTE=-0.73) and isomer pair
    ANC_06 (s-BPDA+TFMB, CLTE=18) / ANC_12 (i-BPDA+TFMB, CLTE=68) first for early verification.
  - Strict idempotent resume: skips any completed Stage 4a or upgraded Stage 4b automatically.
  - Incremental persistence: after EACH anchor finishes, immediately refreshes the unified
    3D feature store (`/home/hanyi/HJF/PI_ClosedLoop/data/md_3d_feature_store.csv`) and
    progress tracker (`/home/hanyi/HJF/PI_ClosedLoop/md_runs/phase1_2_progress.json`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime

import pandas as pd

ROOT = "/home/hanyi/HJF/PI_ClosedLoop"
sys.path.insert(0, f"{ROOT}/code")
from pcff_pipeline import run_stage4a, run_stage4b, analyze_stage4b, backfill_stage4a_rod_features  # noqa: E402

ANCHORS_CSV = f"{ROOT}/data/phase1_anchors_12.csv"
MD_ROOT = f"{ROOT}/md_runs"
STORE_CSV = f"{ROOT}/data/md_3d_feature_store.csv"
PROGRESS_JSON = f"{MD_ROOT}/phase1_2_progress.json"

# Run priority: ANC_01 (already done), then extreme rigid rod + isomer pair first,
# then remaining ~3.8k-atom anchors, then the two ~5.2k-atom anchors last.
RUN_ORDER = [
    "ANC_01",
    "ANC_02",
    "ANC_06",
    "ANC_12",
    "ANC_03",
    "ANC_04",
    "ANC_05",
    "ANC_08",
    "ANC_10",
    "ANC_11",
    "ANC_07",
    "ANC_09",
]


def ts_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def refresh_feature_store(anc_df: pd.DataFrame, s4b_subdir: str = "stage4b_cooling_v3") -> list[dict]:
    """Rebuild unified md_3d_feature_store.csv from all completed anchors.

    Prefers Stage 4b v3 results (`stage4b_cooling_v3/stage4b_result.json`), falling back
    to legacy `stage4b_cooling/stage4b_result.json` only if v3 has not completed yet.
    """
    rows = []
    progress = []
    for _, r in anc_df.iterrows():
        aid = str(r["anchor_id"])
        wdir = os.path.join(MD_ROOT, aid)
        s4a_p = os.path.join(wdir, "stage4a_equil/stage4a_features.json")
        s4b_v3_p = os.path.join(wdir, s4b_subdir, "stage4b_result.json")
        s4b_leg_p = os.path.join(wdir, "stage4b_cooling/stage4b_result.json")
        if os.path.exists(s4b_v3_p):
            s4b_p, active_s4b_dir = s4b_v3_p, s4b_subdir
        elif os.path.exists(s4b_leg_p):
            s4b_p, active_s4b_dir = s4b_leg_p, "stage4b_cooling"
        else:
            s4b_p, active_s4b_dir = None, None
        topo_p = os.path.join(wdir, "step1_topo/topo_meta.json")

        has_4a = os.path.exists(s4a_p)
        has_4b = s4b_p is not None
        status = "DONE" if (has_4a and has_4b) else ("STAGE4A_ONLY" if has_4a else "PENDING")

        rec = {
            "anchor_id": aid,
            "short_name": r["short_name"],
            "tier1_id": r.get("tier1_id", ""),
            "psmiles": r["psmiles"],
            "exp_tg_c": float(r["exp_tg_c"]),
            "exp_clte_ppm": float(r["exp_clte_ppm"]),
            "status": status,
        }
        if os.path.exists(topo_p):
            tm = json.load(open(topo_p, encoding="utf-8"))
            rec["dp"] = tm.get("dp")
            rec["n_chains"] = tm.get("n_chains")
            rec["total_atoms"] = tm.get("total_atoms")
            rec["single_rod_npr"] = tm.get("single_chain_3d", {}).get("rod_npr")

        if has_4a:
            f4a = json.load(open(s4a_p, encoding="utf-8"))
            for k in (
                "rho_300K_g_cm3", "rho_300K_sd_g_cm3", "spec_vol_300K_cm3_g",
                "ffv_bondi", "ffv_grid_0A", "ced_J_cm3", "hildebrand_MPa05",
                "pe_300K_kcal_mol", "e_nonbond_300K_kcal_mol",
                "R_3D_rod", "R_3D_rod_sd", "R_3D_rg_over_lc", "backbone_contour_A",
                "R_3D_rod_npr", "R_3D_rod_npr_sd", "R_3D_ree_over_lc",
                "R_3D_lp_over_lc", "R_3D_anisotropy_k2", "rg_300K_mean_A",
                "dihedral_fluct_sd_deg", "stage4a_wall_sec",
            ):
                rec[k] = f4a.get(k)

        if has_4b:
            f4b = json.load(open(s4b_p, encoding="utf-8"))
            rec["s4b_subdir"] = active_s4b_dir
            for k in (
                "fit_method", "protocol_version", "t_high_K", "max_v_ratio_guard",
                "md_tg_C", "md_tg_K",
                "md_tg_ols_C", "md_tg_hyperbolic_C", "md_tg_full_untrimmed_C",
                "md_tg_pe_C", "md_tg_evdw_C", "md_tg_epair_C",
                "md_tg_boot_sd_C", "endpoint_swing_drop_hi_C", "endpoint_swing_drop_lo_C",
                "max_endpoint_swing_C", "bilinear_r2", "bilinear_weighted_r2",
                "hyperbolic_weighted_r2", "clte_md_iso_bilinear_ppm",
                "clte_md_iso_hyperbolic_ppm", "clte_md_iso_window_ppm",
                "clte_boot_sd_ppm", "alpha_V_glass_1e4_K", "alpha_V_rubber_1e4_K",
                "rho_cooled_300K_g_cm3", "n_plateaus", "n_plateaus_total", "stage4b_wall_sec",
            ):
                rec[k] = f4b.get(k)
            if f4b.get("alpha_V_glass_1e4_K") and f4b.get("alpha_V_rubber_1e4_K"):
                rec["alpha_V_slope_ratio"] = round(float(f4b["alpha_V_rubber_1e4_K"]) / float(f4b["alpha_V_glass_1e4_K"]), 3)
            rec["n_downweighted"] = len(f4b.get("downweighted_plateaus_K", []))
            rec["n_superheat_trimmed"] = len(f4b.get("superheat_trimmed_plateaus_K", []))
            rec["qc_flags"] = ";".join(f4b.get("qc_flags", []))

        rows.append(rec)
        progress.append({
            "anchor_id": aid,
            "short_name": r["short_name"],
            "status": status,
            "protocol_version": rec.get("protocol_version"),
            "s4b_subdir": active_s4b_dir,
            "t_high_K": rec.get("t_high_K"),
            "total_atoms": rec.get("total_atoms"),
            "exp_tg_c": rec["exp_tg_c"],
            "md_tg_C": rec.get("md_tg_C"),
            "md_tg_boot_sd_C": rec.get("md_tg_boot_sd_C"),
            "md_tg_hyperbolic_C": rec.get("md_tg_hyperbolic_C"),
            "n_superheat_trimmed": rec.get("n_superheat_trimmed"),
            "exp_clte_ppm": rec["exp_clte_ppm"],
            "clte_md_iso_bilinear_ppm": rec.get("clte_md_iso_bilinear_ppm"),
            "R_3D_rod": rec.get("R_3D_rod"),
            "R_3D_rg_over_lc": rec.get("R_3D_rg_over_lc"),
            "R_3D_rod_npr": rec.get("R_3D_rod_npr"),
            "rho_300K_g_cm3": rec.get("rho_300K_g_cm3"),
            "rho_cooled_300K_g_cm3": rec.get("rho_cooled_300K_g_cm3"),
            "stage4a_min": round(rec["stage4a_wall_sec"] / 60.0, 1) if rec.get("stage4a_wall_sec") else None,
            "stage4b_hr": round(rec["stage4b_wall_sec"] / 3600.0, 2) if rec.get("stage4b_wall_sec") else None,
        })

    pd.DataFrame(rows).to_csv(STORE_CSV, index=False, encoding="utf-8-sig")
    summary = {
        "updated_at": ts_now(),
        "completed_count": sum(1 for p in progress if p["status"] == "DONE"),
        "total_count": len(progress),
        "anchors": progress,
    }
    with open(PROGRESS_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return progress


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1.2 Resumable Runner for Experimental Anchors (Unified Stage 4b v3)")
    ap.add_argument("--anchors", nargs="*", default=None, help="Optional subset of anchor IDs to run (e.g. ANC_12 ANC_02 ANC_01)")
    ap.add_argument("--s4b-subdir", default="stage4b_cooling_v3", help="Stage 4b v3 output subdirectory (preserves legacy stage4b_cooling)")
    ap.add_argument("--t-high", type=int, default=None, help="Optional T_high override (default unified v3 900 K)")
    ap.add_argument("--max-v-ratio", type=float, default=1.12, help="Superheat expansion guard V(T)/V(300K) threshold")
    ap.add_argument("--refresh-only", action="store_true", help="Only backfill missing R_3D_rod fields and refresh feature store without running MD")
    args = ap.parse_args()

    anc_df = pd.read_csv(ANCHORS_CSV)
    row_map = {str(r["anchor_id"]): r for _, r in anc_df.iterrows()}
    target_order = args.anchors if args.anchors else RUN_ORDER

    print(f"[{ts_now()}] === Phase 1.2 Runner Started (targets={target_order}, Unified PCFF Stage 4b v3: 900K + guard={args.max_v_ratio}) ===", flush=True)
    if args.refresh_only:
        for aid in target_order:
            wdir = os.path.join(MD_ROOT, aid)
            s4a_p = os.path.join(wdir, "stage4a_equil/stage4a_features.json")
            if os.path.exists(s4a_p):
                f4a = backfill_stage4a_rod_features(wdir)
                print(f"[{ts_now()}]   [BACKFILL {aid}] R_3D_rod={f4a['R_3D_rod']:.4f} +/- {f4a['R_3D_rod_sd']:.4f}, Rg/Lc={f4a['R_3D_rg_over_lc']:.4f}, Lc={f4a['backbone_contour_A']:.2f} A (hist NPR={f4a['R_3D_rod_npr']:.4f})", flush=True)
        refresh_feature_store(anc_df, s4b_subdir=args.s4b_subdir)
        print(f"[{ts_now()}] === Refresh-Only Complete ===", flush=True)
        return

    refresh_feature_store(anc_df, s4b_subdir=args.s4b_subdir)

    for aid in target_order:
        if aid not in row_map:
            continue
        r = row_map[aid]
        wdir = os.path.join(MD_ROOT, aid)
        s4a_p = os.path.join(wdir, "stage4a_equil/stage4a_features.json")
        s4b_v3_p = os.path.join(wdir, args.s4b_subdir, "stage4b_result.json")

        print(f"\n[{ts_now()}] >>> Checking {aid} ({r['short_name']}) | Exp Tg={r['exp_tg_c']} C, CLTE={r['exp_clte_ppm']} ppm/K", flush=True)

        # Stage 4a
        if os.path.exists(s4a_p):
            f4a = json.load(open(s4a_p, encoding="utf-8"))
            if "R_3D_rod" not in f4a or "R_3D_rg_over_lc" not in f4a:
                f4a = backfill_stage4a_rod_features(wdir)
            print(
                f"[{ts_now()}]   [SKIP Stage 4a] Already done: rho={f4a['rho_300K_g_cm3']}, FFV={f4a['ffv_bondi']}, "
                f"CED={f4a['ced_J_cm3']}, R_3D_rod={f4a.get('R_3D_rod')} (Rg/Lc={f4a.get('R_3D_rg_over_lc')})",
                flush=True,
            )
        else:
            try:
                t0 = time.time()
                print(f"[{ts_now()}]   [RUN  Stage 4a] Starting 900K melt + cyclic compression + 300K prod...", flush=True)
                f4a = run_stage4a(wdir)
                print(
                    f"[{ts_now()}]   [DONE Stage 4a] ({(time.time()-t0)/60:.1f} min) "
                    f"rho={f4a['rho_300K_g_cm3']:.4f}, FFV={f4a['ffv_bondi']:.4f}, CED={f4a['ced_J_cm3']:.1f}, "
                    f"R_3D_rod={f4a['R_3D_rod']:.4f} (Rg/Lc={f4a['R_3D_rg_over_lc']:.4f})",
                    flush=True,
                )
                refresh_feature_store(anc_df, s4b_subdir=args.s4b_subdir)
            except Exception as e:
                print(f"[{ts_now()}]   [ERROR Stage 4a] {aid}: {e}", flush=True)
                traceback.print_exc()
                sys.stdout.flush()
                continue

        # Stage 4b v3 (strictly requires protocol_version == 'stage4b_v3' inside args.s4b_subdir)
        need_4b = True
        if os.path.exists(s4b_v3_p):
            f4b_old = json.load(open(s4b_v3_p, encoding="utf-8"))
            if f4b_old.get("protocol_version") == "stage4b_v3" and f4b_old.get("fit_method") == "superheat_guarded_robust_bilinear_v3":
                need_4b = False
                print(
                    f"[{ts_now()}]   [SKIP Stage 4b v3] Already done ({args.s4b_subdir}): T_high={f4b_old.get('t_high_K')}K, "
                    f"MD-Tg={f4b_old['md_tg_C']} C (Hyp={f4b_old.get('md_tg_hyperbolic_C')}, PE={f4b_old.get('md_tg_pe_C')}), "
                    f"CLTE={f4b_old['clte_md_iso_bilinear_ppm']} ppm/K, QC={f4b_old.get('qc_flags')}",
                    flush=True,
                )

        if need_4b:
            try:
                t0 = time.time()
                print(
                    f"[{ts_now()}]   [RUN  Stage 4b v3] Starting unified 900K melt + slow cooling -> {args.s4b_subdir}...",
                    flush=True,
                )
                f4b = run_stage4b(
                    wdir,
                    t_high=args.t_high,
                    max_v_ratio=args.max_v_ratio,
                    s4b_subdir=args.s4b_subdir,
                )
                print(
                    f"[{ts_now()}]   [DONE Stage 4b v3] ({(time.time()-t0)/3600:.2f} h) "
                    f"T_high={f4b.get('t_high_K')}K, MD-Tg={f4b['md_tg_C']} +/- {f4b['md_tg_boot_sd_C']} C "
                    f"(PE={f4b.get('md_tg_pe_C')}, Evdw={f4b.get('md_tg_evdw_C')}), "
                    f"CLTE={f4b['clte_md_iso_bilinear_ppm']} +/- {f4b['clte_boot_sd_ppm']} ppm/K, "
                    f"rho300={f4b.get('rho_cooled_300K_g_cm3')}, QC={f4b.get('qc_flags')}",
                    flush=True,
                )
                refresh_feature_store(anc_df, s4b_subdir=args.s4b_subdir)
            except Exception as e:
                print(f"[{ts_now()}]   [ERROR Stage 4b v3] {aid}: {e}", flush=True)
                traceback.print_exc()
                sys.stdout.flush()
                continue

    print(f"\n[{ts_now()}] === Phase 1.2 Batch Runner Finished ===", flush=True)
    refresh_feature_store(anc_df, s4b_subdir=args.s4b_subdir)


if __name__ == "__main__":
    main()
