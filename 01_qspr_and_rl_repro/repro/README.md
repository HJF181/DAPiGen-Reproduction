# DAPiGen Reproduction (`repro/`)

Self-contained reproduction of DAPiGen (`10.1002/adma.202511099`) with leak-free `formula+y` Group Split QSPR benchmarking and Plan B 5-seed hybrid PPO polyimide generation.

## Directory Map

```text
repro/
├── data/                         # Untouched dataset copies, 66-dim CTE descriptors, RL building blocks & SA table
├── modules/                      # 23 self-contained modules (QSPR models, splitters, polyBERT, RL env & Plan B scorer)
├── AFP_prediction_code/          # 4 property group-split scripts + 5-seed runner
├── FraGAT_prediction_code/       # 4 property group-split scripts + 5-seed runner
├── Descriptors_prediction_code/  # 4 property group-split scripts + 5-seed runner
├── polyBERT_prediction_code/     # 4 property group-split scripts + 5-seed runner
├── RL_PPO_code/                  # Scorer verification, random baseline, and 100-epoch PPO trainer
├── compare_4qspr_5seed.py        # Aggregates all 80 QSPR runs (4 models × 4 properties × 5 seeds)
├── outputs/
│   ├── AFP/ FraGAT/ Descriptors/ polyBERT/   # 5-seed weights, scalers & per-model summaries
│   ├── comparison_4qspr_5seed/               # 4-model horizontal comparison table & figure
│   └── RL_PPO/
│       ├── random_baseline/                  # 500-episode random-action baseline
│       └── ppo_planb_100ep/                  # 100-epoch formal PPO logs, snapshots & evolution plots
└── _archive/                     # Historical references (strict Murcko split backup & early AFP random-split runs)
```

## Key Results Summary

### 1. Leak-Free QSPR Benchmark (`formula+y` Group Split, 5 seeds, Test $R^2$ mean ± SD)
| Property | AFP | FraGAT | Descriptors | polyBERT | Selected for RL (Plan B) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tg** | 0.835 ± 0.063 | 0.626 ± 0.066 | 0.872 ± 0.056 | **0.877 ± 0.015** | `polyBERT` (5-seed) |
| **CTE** | 0.634 ± 0.178 | 0.568 ± 0.158 | **0.736 ± 0.216** | 0.617 ± 0.227 | `Descriptors` (5-seed) |
| **Strength** | 0.634 ± 0.061 | 0.587 ± 0.161 | 0.688 ± 0.053 | **0.698 ± 0.123** | `polyBERT` (5-seed) |
| **Transmittance(400)** | 0.337 ± 0.273 | 0.218 ± 0.538 | 0.478 ± 0.197 | **0.525 ± 0.182** | `polyBERT` (5-seed) |

### 2. RL_PPO Polyimide Generation (Plan B 5-Seed Scorer, Paper Reward `c*(1+S_cte+S_str+S_tg+S_sa)/5`)
| Stage | Valid Rate | Unique PIs | Exact Novelty | Valid Reward (Mean / Max) | $T_{400}$ (%) | CTE (ppm/K) | Strength (MPa) | $T_g$ (°C) | SA Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random (500)** | 14.8% | 74 | 100.0% | 0.3883 / 0.4936 | 71.6 | 31.1 | 103.7 | 380.2 | 3.80 |
| **PPO Ep.50** | 98.7% | 751 | 99.9% | 0.4691 / 0.5427 | 78.0 | 21.7 | 107.0 | 400.3 | 3.47 |
| **PPO Ep.60** | 99.6% | 346 | 100.0% | 0.4939 / 0.5427 | 79.9 | 17.4 | 101.1 | 404.9 | 3.37 |
| **PPO Ep.100** | 100.0% | 8 | 100.0% | 0.5338 / 0.5427 | 82.0 | 9.6 | 123.3 | 413.0 | 3.39 |

## Quick Commands (Remote `dapigen` env)
```bash
export PYTHONPATH=/home/hanyi/HJF/DAPiGen-main
python repro/RL_PPO_code/verify_planb_scorer.py --n-samples 20 --device cuda
python repro/RL_PPO_code/run_random_baseline.py --episodes 500 --seed 2024 --device cuda
python repro/RL_PPO_code/train_ppo_planb.py --epochs 100 --eval-every 10 --eval-episodes 1000 --seed 2024
```
