# DAPiGen 文献独立复现、严谨性审计与全原子 MD 验证报告

> **复现目标论文**：DAPiGen — *De novo* Design of Polyimides Leveraging Deep Reinforcement Learning Agent (*Advanced Materials*, 2026, DOI: [`10.1002/adma.202511099`](https://doi.org/10.1002/adma.202511099))  
> **仓库用途**：向导师如实汇报该论文的完整独立复现结果、源码与实验层面的方法学不严谨之处，以及前期开展全原子分子动力学（LAMMPS + PCFF/AM1-BCC）验证过程中遇到的问题、排雷方案与客观局限。  
> **详细汇报正文**：请优先阅读 [**`docs/REPORT_FOR_ADVISOR.md`**](docs/REPORT_FOR_ADVISOR.md)（包含全部代码证据、定量对照表与模拟踩坑实录）。

---

## 一、核心结论速览（给老师的一页摘要）

我们对 DAPiGen 论文的 **QSPR 性质预测（4 类模型 × 4 个性质 × 5 种子 = 80 次训练）**、**RL_PPO 聚酰亚胺生成（100 epochs）** 进行了完全自包含的独立复现，并对生成排第一的候选分子（`TOP1_PPO`）及 4 个经典实验聚酰亚胺锚点开展了 **全原子分子动力学（MD）验真**。总体结论是：**论文的端到端工程流程可以跑通，但其核心评价体系与实验结论存在多处明显不严谨之处，纸面指标存在显著高估。**

### 1. 论文方法学不严谨之处（均有源码与复现数据实证）

| 序号 | 发现的问题 | 源码 / 复现铁证 | 实际影响 |
| :---: | :--- | :--- | :--- |
| **1** | **随机切分导致同分子家族数据泄漏** | 4 个原始数据集含 21.6%–26.8% 同分子式/同实验值重复行（如 `transmittance(400)` 389 行仅 305 组）；原代码用纯随机切分，同一家族同时落入训练与测试集 | 切换至零重叠 `formula+y` 整组划分后，AFP 的 `transmittance(400)` 测试 $R^2$ 从随机划分 **`0.883`** 暴跌至 **`0.337 ± 0.273`**（最低 `-0.121`） |
| **2** | **显式“挑测试集划分种子”（Seed Cherry-Picking）** | 原仓库 `QSPR/GNN/Seed_Tuning.py` 随机循环试 100 个划分种子挑 `test_R2` 最高的，再在 `Ensembling.py` 硬编码 `splitting_seed = [825, 854, 331, 525]` 并在同一测试集上调参集成 | 真实 5 种子均值大幅低于论文单种子高分，且方差极大（如 CTE 最优 `Descriptors` 5 种子跨度 `0.355 ~ 0.882`；透光率全员 $\le 0.525$） |
| **3** | **描述符模型存在全数据集特征筛选泄漏** | 原仓库 `QSPR/Descriptors/data_process.py` 在划分训练/测试集**之前**，对全集做 `MinMaxScaler`、按全集 `corr(target)` 去冗余并跑全集 `RidgeCV` 选特征 | 测试集标签信息提前泄入特征工程，进一步虚高描述符模型表现 |
| **4** | **RL_PPO 后期严重模式坍缩 & 单步贪心刷分** | 100-epoch 复现中有效率升至 `100%`，但 1,000 次采样里的唯一分子数从 Ep.40 的 **`899`** 暴跌至 Ep.80 的 **`56`**、Ep.100 仅剩 **`8` 个（唯一率 `0.8%`）**；且原环境 `env.py` 单步直接 `np.argmax(rewards)` 放大代理高估 | 强化学习并非学会化学规律，而是在少数高估碎片组合上反复刷分（Reward Hacking），且候选单体偏离常规易合成空间 |
| **5** | **2D 代理预测的“超低 CTE”在 3D MD 中无法落地** | `TOP1_PPO` 的 2D 预测为 `CTE = 5.90 ppm/K, Tg = 409.3 °C`；但 `10 链 × DP=20`（7,020 原子）PCFF+AM1-BCC 全原子 MD 实测**各向同性 CLTE = `48.9 ppm/K`**（与普通基准 PI `46.8–59.1 ppm/K` 同档），MD $T_g = 381.3\ ^\circ\text{C}$ | 仅靠 2D SMILES 预测将“实验薄膜面内取向低膨胀”混淆为单分子固有属性，缺乏 3D 链刚性与成膜取向物理支撑 |

### 2. 前期全原子 MD 模拟遇到的主要问题与现状（如实汇报）

我们在用 LAMMPS + PCFF/AM1-BCC 做 3D 物理验真时，并没有“一跑就准”，而是先后踩中并排查了 **7 个典型工程与物理问题**（详见 [`docs/REPORT_FOR_ADVISOR.md`](docs/REPORT_FOR_ADVISOR.md) 第四节）：
1. **力场选型偏差**：GAFF2+AM1-BCC 在 Kapton 上平衡密度偏低（`1.304 g/cm³`），改用 PCFF Class II（`1.351–1.354 g/cm³`）。
2. **人工补丁误锁柔性醚键**：早期见零就补把二苯醚铰链 `cp-cp-o-cp` 锁死，导致 Kapton 模拟 $T_g$ 虚高至 `543.1 °C`（+151 °C），建立物理白名单后消除。
3. **官方 `pcff.frc` 跨环联苯倒扣山顶 Bug**：官方力场把苯环内顺式参数误赋给外环 `180°` 联苯单键，导致 `PMDA+p-TPDA` 势能高达 `+9,851 kcal/mol`、苯环严重扭曲；通过编写图论拓扑自动切分器根治（并一并拦截苯并噁唑外环角错配、BTDA 酮碳错映射 sp3、弯折链自穿环 3 个隐蔽隐患）。
4. **快降温过热尾劫持与 850 K 撞顶**：v2 从 975 K 快降温时刚性联苯体系全部卡死在 850 K 拟合上界；升级为 **v3 慢降温（900→250 K + `V/V300 ≤ 1.12` 守卫）** 后消除。
5. **链直度特征定义倒挂**：传统 `NPR` 形状因子把卷曲线团误判成高棒状度；改用高分子标度指标 **`Rg / sqrt(Lc)`** 后与实验面内 CLTE 单调一致。
6. **超算跨机迁移与步长稳定性**：`TOP1_PPO`（含并环双酰亚胺 + 氯酚联苯）在 800 K 后通过可移植 `write_data` 迁移至课题组超算，降步长至 `dt = 0.5 fs` 跑完 775→250 K 全部 27 个温阶。
7. **尚未完全消除的客观物理局限**：即使升至 `DP=20` + AM1-BCC，慢降温下部分刚性体系（如 `ANC_01`、`ANC_02`）的 MD-$T_g$ 仍系统性低于实验值 `65–103 °C`，且三维无定形各向同性盒子无法直接复现强取向薄膜的负/超低面内 CLTE（如 `ANC_02` 实验 `-0.73` vs MD 各向同性 `50.4 ppm/K`），需要结合链刚性描述符做标定。

---

## 二、核心复现图表一览

### 1. 去泄漏 4 模型 × 4 性质 × 5 种子 QSPR 横向基准对比
![4-Model 5-Seed Leak-Free QSPR Comparison](figures/qspr_4models_5seed_comparison.png)

| Property | Rows / Groups | AFP ($R^2$) | FraGAT ($R^2$) | Descriptors ($R^2$) | polyBERT ($R^2$) | Plan B 选用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tg`** | 936 / 685 | 0.835 ± 0.063 | 0.626 ± 0.066 | 0.872 ± 0.056 | **0.877 ± 0.015** | `polyBERT` (5-seed) |
| **`CTE`** | 454 / 355 | 0.634 ± 0.178 | 0.568 ± 0.158 | **0.736 ± 0.216** | 0.617 ± 0.227 | `Descriptors` (5-seed) |
| **`Strength`** | 764 / 564 | 0.634 ± 0.061 | 0.587 ± 0.161 | 0.688 ± 0.053 | **0.698 ± 0.123** | `polyBERT` (5-seed) |
| **`Transmittance(400)`** | 389 / 305 | 0.337 ± 0.273 | 0.218 ± 0.538 | 0.478 ± 0.197 | **0.525 ± 0.182** | `polyBERT` (5-seed) |

### 2. RL_PPO 100-Epoch 训练演化与模式坍缩
![PPO Summary](figures/ppo_summary.png)
![PPO Property Evolution](figures/ppo_properties_evolution.png)

### 3. 全原子 MD 验证（4 基准锚点 DP=20 + PPO Top-1 超算实测）
![DP20 4 Anchors V(T)](figures/dp20_bcc_4anchors_vt.png)
![TOP1_PPO Cooling Curve](figures/top1_ppo_cooling_vt.png)

---

## 三、仓库目录结构说明

```text
DAPiGen-Reproduction-Audit/
├── README.md                                  # 本页：核心结论、关键图表与目录导航
├── MANIFEST_SHA256.txt                        # 关键数据、结果表与图表的 SHA256 完整性校验清单
├── docs/
│   ├── REPORT_FOR_ADVISOR.md                  # 【推荐阅读】给老师的完整审计与模拟复盘报告
│   └── md_troubleshooting_notes/              # 前期 MD 排雷过程的三份阶段性诊断记录
├── figures/                                   # 8 张核心高清对比与诊断图汇总
├── 01_qspr_and_rl_repro/                      # 自包含的 DAPiGen QSPR + RL_PPO 复现工程
│   └── repro/
│       ├── data/                              # 原始数据集副本、描述符特征、RL 碎片库与 SA 字典
│       ├── modules/                           # 23 个无外部隐式依赖的核心模块
│       ├── *_prediction_code/                 # AFP / FraGAT / Descriptors / polyBERT 独立脚本
│       ├── RL_PPO_code/                       # Plan B 校验、随机基线与 100-epoch PPO 脚本
│       ├── compare_4qspr_5seed.py             # 80 次 QSPR 实验横向汇总画图脚本
│       └── outputs/                           # 全部 JSON/CSV 指标、预测值、训练日志、快照与图表（不含 .pt 大权重）
└── 02_md_validation/                          # 全原子 MD 验证（LAMMPS + PCFF/AM1-BCC）
    ├── code/                                  # 建链、PCFF 自动补丁/拓扑切分、Stage 4A/4B 与分析脚本
    ├── data/                                  # 12 实验锚点表、结果总表与 2D 分子结构图
    ├── md_runs_dp8_pcff/                      # DP=8 四锚点干净降温数据与 1 份完整 LAMMPS 输入模板
    ├── md_runs_dp20_and_ff_compare/           # DP=20 四锚点汇总表、ANC_01 DP=20 与三力场对比数据
    └── hpc_top1_ppo/                          # TOP1_PPO 超算 27 温阶降温数据、Slurm 与 dt=0.5 fs 续跑脚本
```

> **说明**：为保持仓库轻量易浏览（约 `34 MB`），本仓库刻意不包含 `.pt` 模型权重文件与 LAMMPS 二进制 `.restart` / 大轨迹文件；所有实验指标 JSON、预测明细 CSV、训练快照、降温曲线数据及可一键复现的完整源代码均已完整保留。

---

## 四、快速复现命令参考

```bash
# 1) QSPR 4 模型 × 4 性质 × 5 种子横向汇总（在 01_qspr_and_rl_repro 目录下）
export PYTHONPATH=$(pwd)/01_qspr_and_rl_repro
python 01_qspr_and_rl_repro/repro/compare_4qspr_5seed.py

# 2) RL_PPO 随机基线与 100-epoch 正式训练（需先训练/准备 5-seed QSPR 权重与本地 polyBERT 模型）
python 01_qspr_and_rl_repro/repro/RL_PPO_code/run_random_baseline.py --episodes 500 --seed 2024 --device cuda
python 01_qspr_and_rl_repro/repro/RL_PPO_code/train_ppo_planb.py --epochs 100 --eval-every 10 --eval-episodes 1000 --seed 2024

# 3) 本地复现 MD 降温曲线分析与作图
python 02_md_validation/code/analyze_md_simple.py
```
