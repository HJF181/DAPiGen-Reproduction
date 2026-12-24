import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent   # DAPiGen-main/repro/AFP_prediction_code
REPRO_DIR = SCRIPT_DIR.parent                  # DAPiGen-main/repro

PROPERTY_CONFIG = {
    "tg": {
        "script": "run_tg_afp_group.py",
        "label": "Tg",
        "seeds": [525, 42, 123, 2023, 2024],
    },
    "cte": {
        "script": "run_cte_afp_group.py",
        "label": "CTE",
        "seeds": [854, 42, 123, 2023, 2024],
    },
    "strength": {
        "script": "run_strength_afp_group.py",
        "label": "Strength",
        "seeds": [331, 42, 123, 2023, 2024],
    },
    "transmittance": {
        "script": "run_transmittance_afp_group.py",
        "label": "Transmittance(400)",
        "seeds": [825, 42, 123, 2023, 2024],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def agg_stats(values):
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": round(float(mean_v), 4),
        "std": round(float(std_v), 4),
        "min": round(float(min(values)), 4),
        "max": round(float(max(values)), 4),
    }


def make_comparison_plot(summary_rows, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["label"] for r in summary_rows]
    x = list(range(len(labels)))
    means = [r["test_R2"]["mean"] for r in summary_rows]
    stds = [r["test_R2"]["std"] for r in summary_rows]
    random_r2 = [r["random_test_R2"] for r in summary_rows]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    bar_w = 0.36
    x_rand = [i - bar_w / 2 for i in x]
    x_grp = [i + bar_w / 2 for i in x]

    # Random baseline bars (only where available)
    if all(v is not None for v in random_r2):
        ax.bar(
            x_rand,
            random_r2,
            width=bar_w,
            color="#B8C4D4",
            edgecolor="#5C6F84",
            linewidth=0.9,
            label="Random Split (1-seed baseline)",
        )
        for xi, rv in zip(x_rand, random_r2):
            ax.text(xi, rv + 0.015, f"{rv:.3f}", ha="center", va="bottom", fontsize=8, color="#4A5568")

    # 5-seed Group Split bars with sample std error bars + individual seed dots
    ax.bar(
        x_grp,
        means,
        yerr=stds,
        width=bar_w,
        color="#4C78A8",
        edgecolor="#2B4C7E",
        linewidth=0.9,
        capsize=4,
        error_kw={"elinewidth": 1.2, "ecolor": "#1A202C"},
        label="Group Split formula+y (5-seed mean ± std)",
    )
    for i, r in enumerate(summary_rows):
        seed_vals = [s["test_R2"] for s in r["per_seed"]]
        offsets = [((j - (len(seed_vals) - 1) / 2) * 0.038) for j in range(len(seed_vals))]
        ax.scatter(
            [x_grp[i] + off for off in offsets],
            seed_vals,
            color="#E45756",
            edgecolors="white",
            linewidths=0.5,
            s=28,
            zorder=5,
            label="Individual split seeds (n=5)" if i == 0 else None,
        )
        top_y = max(means[i] + stds[i], max(seed_vals))
        ax.text(
            x_grp[i],
            top_y + 0.02,
            f"{means[i]:.3f}±{stds[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#1A365D",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Test R²", fontsize=10)
    ax.set_title("AFP Test R²: Random vs Group Split (formula+y, 5 seeds)", fontsize=11)
    y_min = min(0.0, min(min(s["test_R2"] for s in r["per_seed"]) for r in summary_rows) - 0.08)
    ax.set_ylim(y_min, 1.06)
    ax.axhline(0.0, color="#CBD5E0", linewidth=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Run 5-seed Group Split (formula_value) for all 4 AFP properties and aggregate mean ± std."
    )
    parser.add_argument(
        "--properties",
        nargs="+",
        choices=list(PROPERTY_CONFIG.keys()),
        default=list(PROPERTY_CONFIG.keys()),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional override seed list for all selected properties.",
    )
    parser.add_argument("--model-seed", type=int, default=2023)
    parser.add_argument("--max-epoch", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--out-tag", type=str, default="out_group_formula_value_5seed")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=REPRO_DIR / "outputs" / "AFP" / "summary_group_formula_value_5seed",
    )
    args = parser.parse_args()

    t_all = time.time()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for prop in args.properties:
        cfg = PROPERTY_CONFIG[prop]
        seeds = args.seeds if args.seeds is not None else cfg["seeds"]
        prop_base = REPRO_DIR / "outputs" / "AFP" / prop
        out_root = prop_base / args.out_tag
        out_root.mkdir(parents=True, exist_ok=True)

        per_seed = []
        input_sha = None
        n_raw = None
        n_groups = None

        for seed in seeds:
            seed_dir = out_root / f"seed_{seed}"
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / cfg["script"]),
                "--group-by", "formula_value",
                "--split-seed", str(seed),
                "--model-seed", str(args.model_seed),
                "--max-epoch", str(args.max_epoch),
                "--patience", str(args.patience),
                "--out-dir", str(seed_dir),
            ]
            print(f"\n>>> [{prop}] Running formula_value split_seed={seed} ...", flush=True)
            t0 = time.time()
            proc = subprocess.run(cmd, check=True)
            assert proc.returncode == 0

            metrics_file = seed_dir / f"{prop}_metrics.json"
            m = json.loads(metrics_file.read_text(encoding="utf-8"))
            c = m["counts"]
            assert c["group_overlap_train_val"] == 0, f"{prop} seed {seed}: train/val overlap!"
            assert c["group_overlap_train_test"] == 0, f"{prop} seed {seed}: train/test overlap!"
            assert c["group_overlap_val_test"] == 0, f"{prop} seed {seed}: val/test overlap!"

            input_sha = m["input_sha256"]
            n_raw = c["raw_rows"]
            n_groups = c["n_groups_total"]
            te = m["metrics"]["test"]
            va = m["metrics"]["val"]
            tr = m["metrics"]["train"]
            print(
                f"    [{prop} seed={seed}] done in {time.time() - t0:.1f}s | "
                f"n={c['train_n']}/{c['val_n']}/{c['test_n']} | "
                f"test R2={te['R2']:.4f}, RMSE={te['RMSE']:.3f}, MAE={te['MAE']:.3f}",
                flush=True,
            )
            per_seed.append({
                "split_seed": seed,
                "train_n": c["train_n"],
                "val_n": c["val_n"],
                "test_n": c["test_n"],
                "n_groups_train": c["n_groups_train"],
                "n_groups_val": c["n_groups_val"],
                "n_groups_test": c["n_groups_test"],
                "group_overlap": [
                    c["group_overlap_train_val"],
                    c["group_overlap_train_test"],
                    c["group_overlap_val_test"],
                ],
                "best_epoch": m["best_epoch"],
                "epochs_run": m["epochs_run"],
                "elapsed_sec": m["elapsed_sec"],
                "train_R2": tr["R2"],
                "val_R2": va["R2"],
                "test_R2": te["R2"],
                "test_RMSE": te["RMSE"],
                "test_MAE": te["MAE"],
                "metrics_json": str(metrics_file),
                "metrics_sha256": sha256_file(metrics_file),
            })

        # Optional Random baseline lookup
        rand_file = prop_base / "out_run" / f"{prop}_metrics.json"
        rand_r2, rand_rmse, rand_mae = None, None, None
        if rand_file.exists():
            rm = json.loads(rand_file.read_text(encoding="utf-8"))
            rand_r2 = rm["metrics"]["test"]["R2"]
            rand_rmse = rm["metrics"]["test"]["RMSE"]
            rand_mae = rm["metrics"]["test"]["MAE"]

        prop_summary = {
            "property": prop,
            "label": cfg["label"],
            "group_by": "formula_value",
            "model_seed": args.model_seed,
            "split_seeds": seeds,
            "std_ddof": 1,
            "n_rows": n_raw,
            "n_groups_total": n_groups,
            "input_sha256": input_sha,
            "all_zero_overlap": all(s["group_overlap"] == [0, 0, 0] for s in per_seed),
            "random_test_R2": rand_r2,
            "random_test_RMSE": rand_rmse,
            "random_test_MAE": rand_mae,
            "train_R2": agg_stats([s["train_R2"] for s in per_seed]),
            "val_R2": agg_stats([s["val_R2"] for s in per_seed]),
            "test_R2": agg_stats([s["test_R2"] for s in per_seed]),
            "test_RMSE": agg_stats([s["test_RMSE"] for s in per_seed]),
            "test_MAE": agg_stats([s["test_MAE"] for s in per_seed]),
            "per_seed": per_seed,
        }
        prop_json = out_root / f"{prop}_5seed_summary.json"
        prop_json.write_text(json.dumps(prop_summary, indent=2), encoding="utf-8")
        summary_rows.append(prop_summary)

    # Write combined CSV table
    csv_path = args.summary_dir / "afp_5seed_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "property", "n_rows", "n_groups", "split_seeds",
            "random_test_R2", "random_test_RMSE",
            "group_test_R2_mean", "group_test_R2_std", "group_test_R2_min", "group_test_R2_max",
            "group_test_RMSE_mean", "group_test_RMSE_std",
            "group_test_MAE_mean", "group_test_MAE_std",
            "all_zero_overlap",
        ])
        for r in summary_rows:
            writer.writerow([
                r["property"], r["n_rows"], r["n_groups_total"],
                ";".join(str(s) for s in r["split_seeds"]),
                r["random_test_R2"], r["random_test_RMSE"],
                r["test_R2"]["mean"], r["test_R2"]["std"], r["test_R2"]["min"], r["test_R2"]["max"],
                r["test_RMSE"]["mean"], r["test_RMSE"]["std"],
                r["test_MAE"]["mean"], r["test_MAE"]["std"],
                r["all_zero_overlap"],
            ])

    png_path = args.summary_dir / "afp_5seed_r2_comparison.png"
    make_comparison_plot(summary_rows, png_path)

    total_elapsed = round(time.time() - t_all, 2)
    combined = {
        "group_by": "formula_value",
        "model_seed": args.model_seed,
        "max_epoch": args.max_epoch,
        "patience": args.patience,
        "std_ddof": 1,
        "total_elapsed_sec": total_elapsed,
        "properties": summary_rows,
        "output_sha256": {
            "afp_5seed_table.csv": sha256_file(csv_path),
            "afp_5seed_r2_comparison.png": sha256_file(png_path),
        },
    }
    json_path = args.summary_dir / "afp_5seed_summary.json"
    json_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {total_elapsed:.1f}s ===")
    print(f"Summary JSON: {json_path}")
    print(f"Summary CSV : {csv_path}")
    print(f"Summary PNG : {png_path}")


if __name__ == "__main__":
    main()
