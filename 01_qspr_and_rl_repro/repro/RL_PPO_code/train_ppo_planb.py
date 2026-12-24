"""Train Ray RLlib PPO in PIEnvValueMax using Plan B 5-Seed Hybrid Scorer.

Architecture for single-GPU workstation (RTX 2070 8GB + 8-core CPU):
  - Rollout workers run on CPU with single-threaded PyTorch + persistent in-memory
    polyBERT/MLP/66-dim Mordred scorer (zero GPU contention, zero repeated disk loads).
  - PPO learner updates policy on GPU (num_gpus=1).
  - Periodic evaluation rollouts run on GPU using a single shared in-memory scorer.
"""

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ray
from ray.rllib.agents.ppo import DEFAULT_CONFIG as PPO_DEFAULT_CONFIG
from ray.rllib.agents.ppo import PPOTrainer
from rdkit import Chem, DataStructs
from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect as Morgan

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPRO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.modules.rl_env import PIEnvValueMax, make_env_config
from repro.modules.rl_scorer import HybridPlanBScorer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_reference_pi(ref_csv_path: Path):
    ref_df = pd.read_csv(ref_csv_path)
    col = "smile" if "smile" in ref_df.columns else ref_df.columns[0]
    ref_canon = set()
    ref_fps = []
    for s in ref_df[col].dropna().astype(str):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ref_canon.add(Chem.MolToSmiles(m))
            ref_fps.append(Morgan(m, 3, nBits=2048))
    return ref_canon, ref_fps


def compute_novelty_diversity(unique_smiles, ref_canon, ref_fps):
    if not unique_smiles:
        return {
            "exact_novelty": 0.0,
            "tanimoto_lt04_novelty": 0.0,
            "internal_diversity": 0.0,
        }
    exact_novel = 0
    tanimoto_novel = 0
    gen_fps = []
    for s in unique_smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        cs = Chem.MolToSmiles(m)
        if cs not in ref_canon:
            exact_novel += 1
        fp = Morgan(m, 3, nBits=2048)
        gen_fps.append(fp)
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
        if max(sims) < 0.4:
            tanimoto_novel += 1

    n = len(gen_fps)
    diversity = 0.0
    if n >= 2:
        sim_sum = 0.0
        for i in range(1, n):
            sim_sum += sum(DataStructs.BulkTanimotoSimilarity(gen_fps[i], gen_fps[:i]))
        diversity = 1.0 - sim_sum / (n * (n - 1) / 2.0)

    return {
        "exact_novelty": round(exact_novel / max(n, 1), 4),
        "tanimoto_lt04_novelty": round(tanimoto_novel / max(n, 1), 4),
        "internal_diversity": round(float(diversity), 4),
    }


def evaluate_policy(
    policy,
    eval_env: PIEnvValueMax,
    n_episodes: int,
    ref_canon,
    ref_fps,
    out_csv: Path,
    eval_seed: int,
):
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    eval_env.seed(eval_seed)

    t0 = time.time()
    records = []
    fail_counter = Counter()
    for ep in range(1, n_episodes + 1):
        a1_list, a2_list = [], []
        obs = eval_env.reset()
        while True:
            action = policy.compute_single_action(obs, explore=True)[0]
            obs, reward, done, info = eval_env.step(action)
            a1_list.append(info["prev_action"][0])
            a2_list.append(info["prev_action"][1])
            if done:
                if eval_env.PI == "None":
                    fail_counter[eval_env.fail_reason or "unknown"] += 1
                records.append(
                    {
                        "episode": ep,
                        "PI": eval_env.PI,
                        "dianhydride": eval_env.dianhydride_final,
                        "diamine": eval_env.diamine_final,
                        "A_1": ",".join(map(str, a1_list)),
                        "A_2": ",".join(map(str, a2_list)),
                        "steps": len(a1_list),
                        "transmittance": eval_env.transmittance,
                        "cte": eval_env.cte,
                        "strength": eval_env.strength,
                        "tg": eval_env.tg,
                        "SaScore": eval_env.SaScore,
                        "reward": float(reward),
                        "transmittance_std": eval_env.transmittance_std,
                        "cte_std": eval_env.cte_std,
                        "strength_std": eval_env.strength_std,
                        "tg_std": eval_env.tg_std,
                        "fail_reason": eval_env.fail_reason,
                    }
                )
                break

    elapsed = time.time() - t0
    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)

    valid_df = df[df["PI"] != "None"].copy().reset_index(drop=True)
    valid_smiles = valid_df["PI"].tolist()
    unique_smiles = sorted(set(valid_smiles))
    nd_metrics = compute_novelty_diversity(unique_smiles, ref_canon, ref_fps)

    def _mean_std(col: str):
        if len(valid_df) == 0:
            return {"mean": None, "std": None, "median": None, "max": None}
        s = valid_df[col]
        return {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
            "median": round(float(s.median()), 4),
            "max": round(float(s.max()), 4),
        }

    top5 = []
    if len(valid_df) > 0:
        for _, r in valid_df.drop_duplicates(subset=["PI"]).sort_values("reward", ascending=False).head(5).iterrows():
            top5.append(
                {
                    "PI": r["PI"],
                    "reward": float(r["reward"]),
                    "transmittance": float(r["transmittance"]),
                    "cte": float(r["cte"]),
                    "strength": float(r["strength"]),
                    "tg": float(r["tg"]),
                    "SaScore": float(r["SaScore"]),
                    "stds": {
                        "trans": float(r["transmittance_std"]),
                        "cte": float(r["cte_std"]),
                        "str": float(r["strength_std"]),
                        "tg": float(r["tg_std"]),
                    },
                }
            )

    summary = {
        "n_episodes": int(n_episodes),
        "eval_sec": round(elapsed, 2),
        "all_episode_reward_mean": round(float(df["reward"].mean()), 4),
        "valid_pi_count": int(len(valid_df)),
        "valid_rate": round(len(valid_df) / max(n_episodes, 1), 4),
        "unique_pi_count": int(len(unique_smiles)),
        "uniqueness_among_valid": round(len(unique_smiles) / max(len(valid_df), 1), 4) if len(valid_df) else 0.0,
        "fail_reasons": dict(fail_counter),
        "novelty_diversity_on_unique": nd_metrics,
        "valid_properties": {
            "reward": _mean_std("reward"),
            "transmittance": _mean_std("transmittance"),
            "cte": _mean_std("cte"),
            "strength": _mean_std("strength"),
            "tg": _mean_std("tg"),
            "SaScore": _mean_std("SaScore"),
        },
        "valid_ensemble_stds": {
            "transmittance_std_mean": round(float(valid_df["transmittance_std"].mean()), 3) if len(valid_df) else None,
            "cte_std_mean": round(float(valid_df["cte_std"].mean()), 3) if len(valid_df) else None,
            "strength_std_mean": round(float(valid_df["strength_std"].mean()), 3) if len(valid_df) else None,
            "tg_std_mean": round(float(valid_df["tg_std"].mean()), 3) if len(valid_df) else None,
        },
        "top5_unique_molecules": top5,
        "csv_sha256": sha256_file(out_csv),
    }
    return summary, valid_df


def plot_summary(
    train_df: pd.DataFrame,
    eval_stages: list,
    random_baseline_summary: dict,
    out_png: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    # Left: PPO training curve (all-episode reward mean)
    ax0 = axes[0]
    ax0.plot(train_df["epoch"], train_df["episode_reward_mean"], "-o", color="#2563EB", lw=2.0, ms=5, label="PPO train reward mean")
    if random_baseline_summary is not None:
        rand_all_mean = (
            random_baseline_summary["generation"]["valid_rate"]
            * random_baseline_summary["valid_property_stats"]["reward"]["mean"]
        )
        ax0.axhline(rand_all_mean, color="#DC2626", ls="--", lw=1.5, label=f"Random baseline ({rand_all_mean:.4f})")
    ax0.set_title("PPO Training Reward (All Episodes)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("PPO Epoch")
    ax0.set_ylabel("Mean Episode Reward")
    ax0.grid(alpha=0.25)
    ax0.legend(frameon=False, fontsize=9)

    # Right: Stage comparison (bars for <=4 points, clean dual-axis lines for >4 points)
    ax1 = axes[1]
    labels = [s["label"] for s in eval_stages]
    valid_rates = [s["valid_rate"] * 100.0 for s in eval_stages]
    valid_rewards = [s["valid_reward_mean"] for s in eval_stages]
    x = np.arange(len(labels))

    if len(labels) <= 4:
        w = 0.36
        b1 = ax1.bar(x - w / 2, valid_rates, width=w, color="#10B981", alpha=0.88, label="Valid PI Rate (%)")
        ax1.set_ylabel("Valid PI Rate (%)", color="#059669")
        ax1.set_ylim(0, max(max(valid_rates) * 1.25, 25))
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.grid(axis="y", alpha=0.2)

        ax1_r = ax1.twinx()
        b2 = ax1_r.bar(x + w / 2, valid_rewards, width=w, color="#F59E0B", alpha=0.88, label="Valid PI Mean Reward")
        ax1_r.set_ylabel("Valid PI Mean Reward", color="#D97706")
        ax1_r.set_ylim(0, max(max(valid_rewards) * 1.25, 0.6))

        for bar, v in zip(b1, valid_rates):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#065F46")
        for bar, v in zip(b2, valid_rewards):
            ax1_r.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color="#92400E")

        ax1.legend([b1, b2], ["Valid PI Rate (%)", "Valid PI Mean Reward"], loc="upper left", frameon=False, fontsize=8.5)
    else:
        l1 = ax1.plot(x, valid_rates, "-o", color="#10B981", lw=2.0, ms=5, label="Valid PI Rate (%)")
        ax1.set_ylabel("Valid PI Rate (%)", color="#059669")
        ax1.set_ylim(0, min(105.0, max(max(valid_rates) * 1.18, 30.0)))
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax1.grid(alpha=0.25)

        ax1_r = ax1.twinx()
        l2 = ax1_r.plot(x, valid_rewards, "-s", color="#F59E0B", lw=2.0, ms=5, label="Valid PI Mean Reward")
        ax1_r.set_ylabel("Valid PI Mean Reward", color="#D97706")
        y_lo = max(0.0, min(valid_rewards) - 0.05)
        y_hi = min(1.0, max(valid_rewards) + 0.06)
        ax1_r.set_ylim(y_lo, max(y_hi, y_lo + 0.15))

        lines = l1 + l2
        ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=False, fontsize=8.5)

    ax1.set_title("Random vs PPO Evaluation Snapshots", fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_properties_evolution(eval_summaries: dict, rand_sum: dict, out_png: Path):
    """Plot evolution of the 4 predicted properties + SA score across PPO epochs."""
    stages = []
    if rand_sum is not None:
        stages.append(("Rand", rand_sum["valid_property_stats"]))
    for key, ev in eval_summaries.items():
        ep_num = key.split("_")[1]
        stages.append((f"Ep.{ep_num}", ev["valid_properties"]))
    if len(stages) < 2:
        return

    labels = [s[0] for s in stages]
    x = np.arange(len(labels))
    specs = [
        ("transmittance", "Transmittance(400) (%)", "Higher is better", "#2563EB"),
        ("cte", "CTE (ppm/K)", "Lower is better", "#DC2626"),
        ("strength", "Strength (MPa)", "Higher is better", "#7C3AED"),
        ("tg", "Tg (°C)", "Higher is better", "#059669"),
        ("SaScore", "SA Score", "Lower is better", "#D97706"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), dpi=160)
    axes_flat = axes.flatten()
    for idx, (key, title, note, color) in enumerate(specs):
        ax = axes_flat[idx]
        means = [s[1][key]["mean"] for s in stages]
        stds = [s[1][key]["std"] or 0.0 for s in stages]
        ax.plot(x, means, "-o", color=color, lw=2.0, ms=4.5)
        ax.fill_between(x, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=color, alpha=0.14)
        ax.set_title(f"{title}\n({note})", fontsize=9.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.grid(alpha=0.25)

    # Panel 6: Novelty & Diversity stability
    ax_nd = axes_flat[5]
    nov_ep_labels = [f"Ep.{k.split('_')[1]}" for k in eval_summaries.keys()]
    xn = np.arange(len(nov_ep_labels))
    exact_nov = [ev["novelty_diversity_on_unique"]["exact_novelty"] * 100.0 for ev in eval_summaries.values()]
    tan_nov = [ev["novelty_diversity_on_unique"]["tanimoto_lt04_novelty"] * 100.0 for ev in eval_summaries.values()]
    div_vals = [ev["novelty_diversity_on_unique"]["internal_diversity"] * 100.0 for ev in eval_summaries.values()]
    ax_nd.plot(xn, exact_nov, "-o", color="#10B981", lw=1.8, ms=4, label="Exact Novelty (%)")
    ax_nd.plot(xn, tan_nov, "-s", color="#2563EB", lw=1.8, ms=4, label="Tanimoto<0.4 (%)")
    ax_nd.plot(xn, div_vals, "-^", color="#F59E0B", lw=1.8, ms=4, label="Diversity (%)")
    ax_nd.set_title("Novelty & Diversity Stability", fontsize=9.8, fontweight="bold")
    ax_nd.set_xticks(xn)
    ax_nd.set_xticklabels(nov_ep_labels, rotation=35, ha="right", fontsize=8)
    ax_nd.set_ylim(0, 108)
    ax_nd.grid(alpha=0.25)
    ax_nd.legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train DAPiGen PPO with Plan B 5-seed hybrid scorer.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--train-batch-size", type=int, default=500)
    parser.add_argument("--sgd-minibatch-size", type=int, default=128)
    parser.add_argument("--num-sgd-iter", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--length", type=int, default=60)
    parser.add_argument("--step-length", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPRO_DIR / "outputs" / "RL_PPO" / "ppo_planb_trial10",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONPATH"] = f"{REPO_ROOT}:{os.environ.get('PYTHONPATH', '')}"

    worker_env_cfg = make_env_config(
        repro_dir=REPRO_DIR,
        length=args.length,
        step_length=args.step_length,
        device="cpu",
        scorer=None,
    )
    worker_env_cfg["CPU_SINGLE_THREAD"] = True

    ppo_cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    ppo_cfg.update(
        {
            "env": PIEnvValueMax,
            "env_config": worker_env_cfg,
            "framework": "torch",
            "seed": args.seed,
            "num_workers": args.num_workers,
            "num_gpus": args.num_gpus,
            "num_gpus_per_worker": 0,
            "train_batch_size": args.train_batch_size,
            "sgd_minibatch_size": args.sgd_minibatch_size,
            "num_sgd_iter": args.num_sgd_iter,
            "lr": args.lr,
            "model": {
                "fcnet_hiddens": [256, 128, 128],
                "fcnet_activation": "relu",
                "max_seq_len": 100,
            },
            "log_level": "ERROR",
        }
    )

    t_total = time.time()
    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    try:
        trainer = PPOTrainer(env=PIEnvValueMax, config=ppo_cfg)

        # Shared GPU scorer & env for fast periodic evaluation
        eval_device = "cuda" if args.num_gpus > 0 else "cpu"
        eval_scorer = HybridPlanBScorer(repro_dir=REPRO_DIR, device=eval_device)
        eval_env_cfg = make_env_config(
            repro_dir=REPRO_DIR,
            length=args.length,
            step_length=args.step_length,
            device=eval_device,
            scorer=eval_scorer,
        )
        eval_env = PIEnvValueMax(eval_env_cfg)
        ref_canon, ref_fps = load_reference_pi(REPRO_DIR / "data" / "rl_ppo" / "PI_reference.csv")

        train_rows = []
        eval_summaries = {}

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            res = trainer.train()
            ep_sec = time.time() - t_ep

            rew_mean = float(res.get("episode_reward_mean", 0.0))
            rew_max = float(res.get("episode_reward_max", 0.0))
            ep_len_mean = float(res.get("episode_len_mean", 0.0))
            eps_iter = int(res.get("episodes_this_iter", 0))
            ts_total = int(res.get("timesteps_total", 0))

            train_rows.append(
                {
                    "epoch": epoch,
                    "episode_reward_mean": round(rew_mean, 5),
                    "episode_reward_max": round(rew_max, 5),
                    "episode_len_mean": round(ep_len_mean, 3),
                    "episodes_this_iter": eps_iter,
                    "timesteps_total": ts_total,
                    "epoch_sec": round(ep_sec, 2),
                }
            )
            print(
                f"[PPO Epoch {epoch:02d}/{args.epochs}] "
                f"rew_mean={rew_mean:.4f} | rew_max={rew_max:.4f} | "
                f"eps={eps_iter} | ts={ts_total} | {ep_sec:.1f}s",
                flush=True,
            )

            pd.DataFrame(train_rows).to_csv(args.out_dir / "train_log.csv", index=False)

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                ckpt_dir = args.out_dir / f"epoch_{epoch}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = trainer.save(str(ckpt_dir))
                policy = trainer.get_policy()
                out_csv = ckpt_dir / f"generate_epoch_{epoch}.csv"
                ev_sum, _ = evaluate_policy(
                    policy=policy,
                    eval_env=eval_env,
                    n_episodes=args.eval_episodes,
                    ref_canon=ref_canon,
                    ref_fps=ref_fps,
                    out_csv=out_csv,
                    eval_seed=args.seed + epoch * 100,
                )
                ev_sum["checkpoint_path"] = str(ckpt_path)
                eval_summaries[f"epoch_{epoch}"] = ev_sum
                print(
                    f"  -> [Eval Epoch {epoch:02d}] valid={ev_sum['valid_pi_count']}/{ev_sum['n_episodes']} "
                    f"({ev_sum['valid_rate']*100:.1f}%) | unique={ev_sum['unique_pi_count']} | "
                    f"valid_rew_mean={ev_sum['valid_properties']['reward']['mean']} | "
                    f"all_ep_rew_mean={ev_sum['all_episode_reward_mean']} | "
                    f"exact_nov={ev_sum['novelty_diversity_on_unique']['exact_novelty']} | "
                    f"tanimoto<0.4={ev_sum['novelty_diversity_on_unique']['tanimoto_lt04_novelty']} | "
                    f"{ev_sum['eval_sec']}s",
                    flush=True,
                )

        # Load random baseline for comparison plot if available
        rand_sum_path = REPRO_DIR / "outputs" / "RL_PPO" / "random_baseline" / "random_baseline_500_summary.json"
        rand_sum = None
        eval_stages = []
        if rand_sum_path.exists():
            with open(rand_sum_path, "r", encoding="utf-8") as f:
                rand_sum = json.load(f)
            eval_stages.append(
                {
                    "label": "Random (500)",
                    "valid_rate": rand_sum["generation"]["valid_rate"],
                    "valid_reward_mean": rand_sum["valid_property_stats"]["reward"]["mean"],
                }
            )
        for key, ev in eval_summaries.items():
            ep_num = key.split("_")[1]
            eval_stages.append(
                {
                    "label": f"PPO Ep.{ep_num}",
                    "valid_rate": ev["valid_rate"],
                    "valid_reward_mean": ev["valid_properties"]["reward"]["mean"] or 0.0,
                }
            )

        train_df = pd.DataFrame(train_rows)
        plot_path = args.out_dir / "ppo_summary.png"
        plot_summary(train_df, eval_stages, rand_sum, plot_path)
        prop_plot_path = args.out_dir / "ppo_properties_evolution.png"
        plot_properties_evolution(eval_summaries, rand_sum, prop_plot_path)

        total_sec = time.time() - t_total
        sha_map = {
            "train_log.csv": sha256_file(args.out_dir / "train_log.csv"),
            "ppo_summary.png": sha256_file(plot_path),
        }
        if prop_plot_path.exists():
            sha_map["ppo_properties_evolution.png"] = sha256_file(prop_plot_path)
        final_summary = {
            "scorer": "Plan B Hybrid 5-Seed Ensemble (Tg/Strength/Trans=polyBERT, CTE=Descriptors-66d)",
            "reward_formula": "c * (1 + S_cte + S_strength + S_tg + S_sa) / 5",
            "params": {
                "epochs": args.epochs,
                "eval_every": args.eval_every,
                "eval_episodes": args.eval_episodes,
                "num_workers": args.num_workers,
                "num_gpus": args.num_gpus,
                "train_batch_size": args.train_batch_size,
                "sgd_minibatch_size": args.sgd_minibatch_size,
                "num_sgd_iter": args.num_sgd_iter,
                "lr": args.lr,
                "length": args.length,
                "step_length": args.step_length,
                "seed": args.seed,
                "fcnet_hiddens": [256, 128, 128],
                "fcnet_activation": "relu",
            },
            "total_sec": round(total_sec, 2),
            "train_log_tail": train_rows[-3:],
            "evaluations": eval_summaries,
            "sha256": sha_map,
        }
        summary_path = args.out_dir / "ppo_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(final_summary, f, indent=2, ensure_ascii=False)
        print(f"All done in {total_sec:.1f}s. Summary: {summary_path}", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
