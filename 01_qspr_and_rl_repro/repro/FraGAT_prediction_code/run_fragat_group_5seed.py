import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_DIR = SCRIPT_DIR.parent

PROPERTY_CONFIG = {
    "tg": {"script": "run_tg_fragat_group.py", "label": "Tg", "seeds": [525, 42, 123, 2023, 2024]},
    "cte": {"script": "run_cte_fragat_group.py", "label": "CTE", "seeds": [854, 42, 123, 2023, 2024]},
    "strength": {"script": "run_strength_fragat_group.py", "label": "Strength", "seeds": [331, 42, 123, 2023, 2024]},
    "transmittance": {"script": "run_transmittance_fragat_group.py", "label": "Transmittance(400)", "seeds": [825, 42, 123, 2023, 2024]},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def agg_stats(values):
    return {
        "mean": round(float(statistics.mean(values)), 4),
        "std": round(float(statistics.stdev(values)) if len(values) > 1 else 0.0, 4),
        "min": round(float(min(values)), 4),
        "max": round(float(max(values)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Run 5-seed formula_value Group Split for FraGAT.")
    parser.add_argument("--properties", nargs="+", choices=list(PROPERTY_CONFIG.keys()), default=list(PROPERTY_CONFIG.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--model-seed", type=int, default=2023)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--max-epoch", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--out-tag", type=str, default="out_group_formula_value_5seed")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=REPRO_DIR / "outputs" / "FraGAT" / "summary_group_formula_value_5seed",
    )
    args = parser.parse_args()

    t_all = time.time()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for prop in args.properties:
        cfg = PROPERTY_CONFIG[prop]
        seeds = args.seeds if args.seeds is not None else cfg["seeds"]
        out_root = REPRO_DIR / "outputs" / "FraGAT" / prop / args.out_tag
        out_root.mkdir(parents=True, exist_ok=True)

        per_seed = []
        input_sha, n_raw, n_groups = None, None, None
        for seed in seeds:
            seed_dir = out_root / f"seed_{seed}"
            cmd = [
                sys.executable, str(SCRIPT_DIR / cfg["script"]),
                "--group-by", "formula_value",
                "--split-seed", str(seed),
                "--model-seed", str(args.model_seed),
                "--batch-size", str(args.batch_size),
                "--max-epoch", str(args.max_epoch),
                "--patience", str(args.patience),
                "--out-dir", str(seed_dir),
            ]
            t0 = time.time()
            subprocess.run(cmd, check=True)
            mf = seed_dir / f"{prop}_metrics.json"
            m = json.loads(mf.read_text(encoding="utf-8"))
            c = m["counts"]
            assert c["group_overlap_train_val"] == 0 and c["group_overlap_train_test"] == 0 and c["group_overlap_val_test"] == 0
            input_sha, n_raw, n_groups = m["input_sha256"], c["raw_rows"], c["n_groups_total"]
            te, va, tr = m["metrics"]["test"], m["metrics"]["val"], m["metrics"]["train"]
            print(
                f"[FraGAT      | {prop:13s} | seed={seed:4d}] {time.time()-t0:4.1f}s | "
                f"n={c['train_n']}/{c['val_n']}/{c['test_n']} | "
                f"test R2={te['R2']:.4f}, RMSE={te['RMSE']:.3f}, MAE={te['MAE']:.3f}",
                flush=True,
            )
            per_seed.append({
                "split_seed": seed, "train_n": c["train_n"], "val_n": c["val_n"], "test_n": c["test_n"],
                "group_overlap": [c["group_overlap_train_val"], c["group_overlap_train_test"], c["group_overlap_val_test"]],
                "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "elapsed_sec": m["elapsed_sec"],
                "train_R2": tr["R2"], "val_R2": va["R2"],
                "test_R2": te["R2"], "test_RMSE": te["RMSE"], "test_MAE": te["MAE"],
                "metrics_json": str(mf), "metrics_sha256": sha256_file(mf),
            })

        prop_summary = {
            "model": "FraGAT", "property": prop, "label": cfg["label"],
            "group_by": "formula_value", "model_seed": args.model_seed, "split_seeds": seeds,
            "std_ddof": 1, "n_rows": n_raw, "n_groups_total": n_groups, "input_sha256": input_sha,
            "all_zero_overlap": all(s["group_overlap"] == [0, 0, 0] for s in per_seed),
            "train_R2": agg_stats([s["train_R2"] for s in per_seed]),
            "val_R2": agg_stats([s["val_R2"] for s in per_seed]),
            "test_R2": agg_stats([s["test_R2"] for s in per_seed]),
            "test_RMSE": agg_stats([s["test_RMSE"] for s in per_seed]),
            "test_MAE": agg_stats([s["test_MAE"] for s in per_seed]),
            "per_seed": per_seed,
        }
        (out_root / f"{prop}_5seed_summary.json").write_text(json.dumps(prop_summary, indent=2), encoding="utf-8")
        summary_rows.append(prop_summary)

    csv_path = args.summary_dir / "fragat_5seed_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "property", "n_rows", "n_groups", "split_seeds",
            "test_R2_mean", "test_R2_std", "test_R2_min", "test_R2_max",
            "test_RMSE_mean", "test_RMSE_std", "test_MAE_mean", "test_MAE_std", "all_zero_overlap",
        ])
        for r in summary_rows:
            w.writerow([
                "FraGAT", r["property"], r["n_rows"], r["n_groups_total"], ";".join(map(str, r["split_seeds"])),
                r["test_R2"]["mean"], r["test_R2"]["std"], r["test_R2"]["min"], r["test_R2"]["max"],
                r["test_RMSE"]["mean"], r["test_RMSE"]["std"], r["test_MAE"]["mean"], r["test_MAE"]["std"],
                r["all_zero_overlap"],
            ])

    combined = {
        "model": "FraGAT", "group_by": "formula_value", "model_seed": args.model_seed,
        "max_epoch": args.max_epoch, "patience": args.patience, "std_ddof": 1,
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "properties": summary_rows,
        "output_sha256": {"fragat_5seed_table.csv": sha256_file(csv_path)},
    }
    json_path = args.summary_dir / "fragat_5seed_summary.json"
    json_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"=== FRAGAT 5-SEED DONE in {combined['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
