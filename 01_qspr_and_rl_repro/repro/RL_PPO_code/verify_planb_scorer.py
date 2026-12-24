"""Scientific verification of Plan B Hybrid 5-Seed Scorer.

Checks:
1. Exact numerical match of compute_paper_reward against DAPiGen Summary_50000.csv rows.
2. Exact numerical alignment between real-time 66-feature Mordred extraction and
   repro/data/descriptors/cte_descriptors_ridge_origin.csv across sample molecules.
3. End-to-end Plan B scoring latency (ms/mol) and prediction sanity check.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPRO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.modules.rl_scorer import HybridPlanBScorer, compute_paper_reward


def verify_reward_formula():
    # Verified directly against RL_PPO/outputs/forward_generation/Summary_50000.csv
    r1, _ = compute_paper_reward(transmittance=45.14, cte=63.7, strength=99.84, tg=266.34, sa_value=3.08)
    r2, _ = compute_paper_reward(transmittance=81.08, cte=22.87, strength=100.89, tg=372.01, sa_value=5.01)
    assert r1 == 0.2108, f"Row 2 reward mismatch: got {r1}, expected 0.2108"
    assert r2 == 0.3923, f"Row 8 reward mismatch: got {r2}, expected 0.3923"
    return {"row2_expected": 0.2108, "row2_got": r1, "row8_expected": 0.3923, "row8_got": r2, "passed": True}


def main():
    parser = argparse.ArgumentParser(description="Verify Plan B Hybrid 5-seed scorer accuracy and speed.")
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    reward_check = verify_reward_formula()
    print("[1/3] Reward formula check:", json.dumps(reward_check))

    t0 = time.time()
    scorer = HybridPlanBScorer(repro_dir=REPRO_DIR, device=args.device)
    load_sec = time.time() - t0
    print(f"[2/3] Loaded Plan B scorer (20 MLPs + polyBERT + 66-dim Mordred + SA) in {load_sec:.2f}s on {scorer.device}")

    cte_csv = REPRO_DIR / "data" / "descriptors" / "cte_descriptors_ridge_origin.csv"
    df = pd.read_csv(cte_csv)
    feat_cols = list(df.columns[4:])
    sample_df = df.iloc[: args.n_samples].reset_index(drop=True)

    # Check Mordred 66-dim alignment & speed
    mordred_times = []
    max_abs_err = 0.0
    max_rel_err = 0.0
    worst_col = ""
    n_failed = 0

    for _, row in sample_df.iterrows():
        smi = str(row["smile"])
        ref = row[feat_cols].to_numpy(dtype=np.float64)
        ts = time.perf_counter()
        got = scorer.cte_extractor.extract(smi)
        mordred_times.append((time.perf_counter() - ts) * 1000.0)
        if got is None:
            n_failed += 1
            continue
        abs_diff = np.abs(got.astype(np.float64) - ref)
        rel_diff = abs_diff / np.maximum(np.abs(ref), 1e-8)
        idx_abs = int(np.argmax(abs_diff))
        if abs_diff[idx_abs] > max_abs_err:
            max_abs_err = float(abs_diff[idx_abs])
            worst_col = feat_cols[idx_abs]
        if float(np.max(rel_diff)) > max_rel_err:
            max_rel_err = float(np.max(rel_diff))

    print(
        f"[2/3] Mordred 66-dim alignment ({args.n_samples} mols): "
        f"failed={n_failed}, max_abs_err={max_abs_err:.3e} (col={worst_col}), "
        f"max_rel_err={max_rel_err:.3e}, mean_time={np.mean(mordred_times):.2f} ms/mol"
    )

    # Full Plan B scoring speed & sanity check (warm up 1st call, time remaining)
    _ = scorer.score_smiles(str(sample_df.iloc[0]["smile"]))
    # Clear encoder cache so timing reflects uncached fresh PI molecules
    scorer.encoder._cached_single.cache_clear()

    score_times = []
    rows_preview = []
    for i, row in sample_df.iterrows():
        smi = str(row["smile"])
        ts = time.perf_counter()
        res = scorer.score_smiles(smi)
        score_times.append((time.perf_counter() - ts) * 1000.0)
        if i < 5:
            rows_preview.append(
                {
                    "true_cte": round(float(row["value_mean"]), 2),
                    "pred_cte": res.cte,
                    "cte_std": res.cte_std,
                    "pred_tg": res.tg,
                    "tg_std": res.tg_std,
                    "pred_str": res.strength,
                    "pred_trans": res.transmittance,
                    "sa": res.sa_score,
                    "reward": res.reward,
                }
            )

    summary = {
        "reward_check": reward_check,
        "load_sec": round(load_sec, 2),
        "n_samples": int(args.n_samples),
        "n_mordred_features": len(feat_cols),
        "mordred_failed": int(n_failed),
        "mordred_max_abs_err": max_abs_err,
        "mordred_worst_col": worst_col,
        "mordred_max_rel_err": max_rel_err,
        "mordred_mean_ms": round(float(np.mean(mordred_times)), 2),
        "total_score_mean_ms": round(float(np.mean(score_times)), 2),
        "preview_first5": rows_preview,
    }
    print("[3/3] Plan B end-to-end summary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
