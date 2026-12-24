"""Run Random-Action Baseline in PIEnvValueMax with Plan B 5-Seed Hybrid Scorer.

Generates a baseline pool of polyimides by uniformly sampling dianhydride and
diamine building blocks, and logs property distributions, ensemble uncertainty
(5-seed std), validity, uniqueness, and novelty against the training reference.
"""

import argparse
from collections import Counter
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect as Morgan

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPRO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.modules.rl_env import PIEnvValueMax, make_env_config


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_novelty_metrics(gen_smiles, ref_csv_path: Path):
    if not gen_smiles:
        return {"exact_novelty": 0.0, "tanimoto_lt04_novelty": 0.0, "ref_count": 0}
    ref_df = pd.read_csv(ref_csv_path)
    col = "smile" if "smile" in ref_df.columns else ref_df.columns[0]
    ref_canon = set()
    ref_fps = []
    for s in ref_df[col].dropna().astype(str):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ref_canon.add(Chem.MolToSmiles(m))
            ref_fps.append(Morgan(m, 3, nBits=2048))

    exact_novel = 0
    tanimoto_novel = 0
    for s in gen_smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        cs = Chem.MolToSmiles(m)
        if cs not in ref_canon:
            exact_novel += 1
        fp = Morgan(m, 3, nBits=2048)
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
        if max(sims) < 0.4:
            tanimoto_novel += 1

    n = len(gen_smiles)
    return {
        "ref_count": int(len(ref_fps)),
        "exact_novelty": round(exact_novel / n, 4),
        "tanimoto_lt04_novelty": round(tanimoto_novel / n, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Random Baseline with Plan B 5-seed Hybrid Scorer.")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--length", type=int, default=60)
    parser.add_argument("--step-length", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPRO_DIR / "outputs" / "RL_PPO" / "random_baseline",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.time()
    cfg = make_env_config(
        repro_dir=REPRO_DIR,
        length=args.length,
        step_length=args.step_length,
        device=args.device,
    )
    env = PIEnvValueMax(cfg)
    env.seed(args.seed)
    n_da = len(cfg["BUILDING_BLOCKS_DIANHYDRIDE"])
    n_dm = len(cfg["BUILDING_BLOCKS_DIAMINE"])
    load_sec = time.time() - t0

    records = []
    fail_counter = Counter()
    t_run = time.time()

    for ep in range(1, args.episodes + 1):
        a1_list, a2_list = [], []
        _ = env.reset()
        while True:
            action = (random.randrange(n_da), random.randrange(n_dm))
            _, reward, done, info = env.step(action)
            a1_list.append(info["prev_action"][0])
            a2_list.append(info["prev_action"][1])
            if done:
                if env.PI == "None":
                    fail_counter[env.fail_reason or "unknown"] += 1
                records.append(
                    {
                        "episode": ep,
                        "PI": env.PI,
                        "dianhydride": env.dianhydride_final,
                        "diamine": env.diamine_final,
                        "A_1": ",".join(map(str, a1_list)),
                        "A_2": ",".join(map(str, a2_list)),
                        "steps": len(a1_list),
                        "transmittance": env.transmittance,
                        "cte": env.cte,
                        "strength": env.strength,
                        "tg": env.tg,
                        "SaScore": env.SaScore,
                        "reward": float(reward),
                        "transmittance_std": env.transmittance_std,
                        "cte_std": env.cte_std,
                        "strength_std": env.strength_std,
                        "tg_std": env.tg_std,
                        "fail_reason": env.fail_reason,
                    }
                )
                break

        if ep % 100 == 0 or ep == args.episodes:
            valid_so_far = sum(1 for r in records if r["PI"] != "None")
            print(f"[Random] {ep}/{args.episodes} episodes | valid_PI={valid_so_far} | elapsed={time.time()-t_run:.1f}s")

    run_sec = time.time() - t_run
    df = pd.DataFrame(records)
    csv_path = args.out_dir / f"random_baseline_{args.episodes}.csv"
    df.to_csv(csv_path, index=False)

    valid_df = df[df["PI"] != "None"].copy().reset_index(drop=True)
    valid_smiles = valid_df["PI"].tolist()
    unique_smiles = sorted(set(valid_smiles))

    ref_csv = REPRO_DIR / "data" / "rl_ppo" / "PI_reference.csv"
    novelty_info = compute_novelty_metrics(unique_smiles, ref_csv)

    def _stats(series: pd.Series):
        if len(series) == 0:
            return {"mean": None, "std": None, "median": None, "min": None, "max": None}
        return {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
            "median": round(float(series.median()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
        }

    top5 = []
    if len(valid_df) > 0:
        for _, r in valid_df.sort_values("reward", ascending=False).head(5).iterrows():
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
        "scorer": "Plan B Hybrid 5-Seed Ensemble (Tg/Strength/Trans=polyBERT, CTE=Descriptors-66d)",
        "reward_formula": "c * (1 + S_cte + S_strength + S_tg + S_sa) / 5",
        "params": {
            "episodes": args.episodes,
            "seed": args.seed,
            "length": args.length,
            "step_length": args.step_length,
            "device": args.device,
            "n_blocks_dianhydride": n_da,
            "n_blocks_diamine": n_dm,
        },
        "timing": {
            "load_sec": round(load_sec, 2),
            "run_sec": round(run_sec, 2),
            "ms_per_episode": round(1000.0 * run_sec / max(args.episodes, 1), 2),
        },
        "generation": {
            "total_episodes": int(args.episodes),
            "valid_pi_count": int(len(valid_df)),
            "valid_rate": round(len(valid_df) / max(args.episodes, 1), 4),
            "unique_pi_count": int(len(unique_smiles)),
            "uniqueness_among_valid": round(len(unique_smiles) / max(len(valid_df), 1), 4) if len(valid_df) else 0.0,
            "fail_reasons": dict(fail_counter),
            "novelty_on_unique": novelty_info,
        },
        "valid_property_stats": {
            "reward": _stats(valid_df["reward"]),
            "transmittance": _stats(valid_df["transmittance"]),
            "cte": _stats(valid_df["cte"]),
            "strength": _stats(valid_df["strength"]),
            "tg": _stats(valid_df["tg"]),
            "SaScore": _stats(valid_df["SaScore"]),
        },
        "valid_ensemble_std_stats": {
            "transmittance_std": _stats(valid_df["transmittance_std"]),
            "cte_std": _stats(valid_df["cte_std"]),
            "strength_std": _stats(valid_df["strength_std"]),
            "tg_std": _stats(valid_df["tg_std"]),
        },
        "top5_molecules": top5,
        "sha256": {
            "blocks_dianhydride.csv": sha256_file(REPRO_DIR / "data" / "rl_ppo" / "blocks_dianhydride.csv"),
            "blocks_diamine.csv": sha256_file(REPRO_DIR / "data" / "rl_ppo" / "blocks_diamine.csv"),
            "fpscores.pkl.gz": sha256_file(REPRO_DIR / "data" / "rl_ppo" / "fpscores.pkl.gz"),
            csv_path.name: sha256_file(csv_path),
        },
    }

    summary_path = args.out_dir / f"random_baseline_{args.episodes}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Summary written to:", summary_path)
    print(json.dumps(summary["generation"], indent=2, ensure_ascii=False))
    print(json.dumps(summary["valid_property_stats"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
