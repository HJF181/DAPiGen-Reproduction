import csv
import hashlib
import json
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parent
OUT_DIR = REPRO_DIR / "outputs" / "comparison_4qspr_5seed"

MODEL_SOURCES = [
    ("AFP", REPRO_DIR / "outputs" / "AFP" / "summary_group_formula_value_5seed" / "afp_5seed_summary.json", "#4C78A8"),
    ("FraGAT", REPRO_DIR / "outputs" / "FraGAT" / "summary_group_formula_value_5seed" / "fragat_5seed_summary.json", "#F58518"),
    ("Descriptors", REPRO_DIR / "outputs" / "Descriptors" / "summary_group_formula_value_5seed" / "descriptors_5seed_summary.json", "#54A24B"),
    ("polyBERT", REPRO_DIR / "outputs" / "polyBERT" / "summary_group_formula_value_5seed" / "polybert_5seed_summary.json", "#B279A2"),
]

PROP_ORDER = ["tg", "cte", "strength", "transmittance"]
PROP_LABELS = {
    "tg": "Tg",
    "cte": "CTE",
    "strength": "Strength",
    "transmittance": "Transmittance(400)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    for model_name, json_path, _ in MODEL_SOURCES:
        assert json_path.exists(), f"Missing summary JSON for {model_name}: {json_path}"
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        data[model_name] = {p["property"]: p for p in raw["properties"]}

    # Write combined tidy CSV
    csv_path = OUT_DIR / "qspr_4models_5seed_table.csv"
    rows = []
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "property", "model", "n_rows", "n_groups",
            "test_R2_mean", "test_R2_std", "test_R2_min", "test_R2_max",
            "test_RMSE_mean", "test_RMSE_std",
            "test_MAE_mean", "test_MAE_std",
            "all_zero_overlap",
        ])
        for prop in PROP_ORDER:
            for model_name, _, _ in MODEL_SOURCES:
                r = data[model_name][prop]
                row = {
                    "property": prop,
                    "label": PROP_LABELS[prop],
                    "model": model_name,
                    "n_rows": r["n_rows"],
                    "n_groups": r["n_groups_total"],
                    "test_R2": r["test_R2"],
                    "test_RMSE": r["test_RMSE"],
                    "test_MAE": r["test_MAE"],
                    "per_seed_R2": [s["test_R2"] for s in r["per_seed"]],
                    "all_zero_overlap": r["all_zero_overlap"],
                }
                rows.append(row)
                w.writerow([
                    prop, model_name, r["n_rows"], r["n_groups_total"],
                    r["test_R2"]["mean"], r["test_R2"]["std"], r["test_R2"]["min"], r["test_R2"]["max"],
                    r["test_RMSE"]["mean"], r["test_RMSE"]["std"],
                    r["test_MAE"]["mean"], r["test_MAE"]["std"],
                    r["all_zero_overlap"],
                ])

    # Plot 4-model side-by-side comparison (Test R2 mean +/- std + 5 individual seed dots)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.6, 5.0), dpi=160)
    n_models = len(MODEL_SOURCES)
    bar_w = 0.19
    x_centers = list(range(len(PROP_ORDER)))

    all_vals = []
    for m_idx, (model_name, _, color) in enumerate(MODEL_SOURCES):
        offset = (m_idx - (n_models - 1) / 2.0) * bar_w
        xs = [xc + offset for xc in x_centers]
        means = [data[model_name][p]["test_R2"]["mean"] for p in PROP_ORDER]
        stds = [data[model_name][p]["test_R2"]["std"] for p in PROP_ORDER]
        ax.bar(
            xs, means, yerr=stds, width=bar_w * 0.92,
            color=color, edgecolor="#1F2937", linewidth=0.7, alpha=0.88,
            capsize=3, error_kw={"elinewidth": 1.0, "ecolor": "#111827"},
            label=model_name,
        )
        for p_idx, prop in enumerate(PROP_ORDER):
            seed_vals = [s["test_R2"] for s in data[model_name][prop]["per_seed"]]
            all_vals.extend(seed_vals)
            all_vals.append(means[p_idx] - stds[p_idx])
            all_vals.append(means[p_idx] + stds[p_idx])
            jitter = [((j - (len(seed_vals) - 1) / 2.0) * 0.018) for j in range(len(seed_vals))]
            ax.scatter(
                [xs[p_idx] + j for j in jitter], seed_vals,
                color="#111827", edgecolors="white", linewidths=0.4, s=16, zorder=5,
                label="Individual seeds (n=5)" if (m_idx == 0 and p_idx == 0) else None,
            )
            top_y = max(means[p_idx] + stds[p_idx], max(seed_vals))
            ax.text(
                xs[p_idx], top_y + 0.018, f"{means[p_idx]:.2f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1F2937",
            )

    ax.set_xticks(x_centers)
    ax.set_xticklabels([PROP_LABELS[p] for p in PROP_ORDER], fontsize=11)
    ax.set_ylabel("Test R² (5-seed mean ± std)", fontsize=10.5)
    ax.set_title("4 QSPR Models Horizontal Comparison (Group Split formula+y, 5 seeds)", fontsize=12, pad=28)
    y_lo = min(-0.05, min(all_vals) - 0.08)
    ax.set_ylim(y_lo, 1.08)
    ax.axhline(0.0, color="#9CA3AF", linewidth=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout()
    png_path = OUT_DIR / "qspr_4models_5seed_comparison.png"
    plt.savefig(png_path)
    plt.close(fig)

    summary = {
        "split_mode": "group_formula_value",
        "std_ddof": 1,
        "models": [m for m, _, _ in MODEL_SOURCES],
        "properties": PROP_ORDER,
        "rows": rows,
        "output_sha256": {
            "qspr_4models_5seed_table.csv": sha256_file(csv_path),
            "qspr_4models_5seed_comparison.png": sha256_file(png_path),
        },
    }
    json_path = OUT_DIR / "qspr_4models_5seed_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"COMPARISON_DONE: {png_path}")


if __name__ == "__main__":
    main()
