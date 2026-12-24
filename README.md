# DAPiGen 论文复现与全原子 MD 验证笔记

> **对应论文**：DAPiGen — *De novo* Design of Polyimides Leveraging Deep Reinforcement Learning Agent (*Advanced Materials*, 2026, DOI: [`10.1002/adma.202511099`](https://doi.org/10.1002/adma.202511099))  
> **仓库说明**：这是自己复现 DAPiGen 论文时整理的代码、数据和记录，包含 QSPR 性质预测、RL_PPO 分子生成，以及后续用 LAMMPS 做全原子分子动力学（MD）验证的过程。  
> **详细记录**：
> - QSPR + RL_PPO 复现与验证笔记：[**`docs/reproduction_notes.md`**](docs/reproduction_notes.md)
> - 全原子 MD 建模与踩坑记录：[**`docs/md_notes.md`**](docs/md_notes.md)

---

## 一、整体复现情况简述

把原论文的主要流程（4 类 QSPR 预测模型 + PPO 强化学习生成）整理成独立目录重新跑了一遍，之后把生成得分排第一的聚酰亚胺（`TOP1_PPO`）连同 4 个常见实验聚酰亚胺一起做了全原子 MD 模拟对比。

整体跑下来，原论文的整套代码思路在补齐环境和脚本后是可以走通的。不过在自己换数据划分方式、多跑几个随机种子，以及做 3D 分子动力学验证时，发现一些结果和原论文里的表现存在一定出入，这里把观察到的现象客观记下来：

1. **数据重复与划分方式的影响**：整理原始 4 个数据集时，发现里面大概有 `21.6%–26.8%` 的行属于分子式和数值相同或非常接近的条目。原代码是按行随机切分的，训练集和测试集里可能会同时出现很接近的分子；如果改成按“分子式+实验值”整组切分（保证不重叠），测试集 $R^2$ 会比随机切分低不少，尤其是透光率 `transmittance(400)`（AFP 从随机切分的 `0.883` 降到整组 5 种子均值 `0.337 ± 0.273`）。
2. **不同随机种子之间的波动较大**：看原代码时注意到，`Seed_Tuning.py` 会跑 100 个划分种子记录测试集 $R^2$，后面的 `Ensembling.py` 固定选用了 `[825, 854, 331, 525]` 这几个种子。改用 5 个常规固定种子重新评估 4 类模型后，除了 `Tg` 比较稳（`polyBERT` 均值 `0.877 ± 0.015`），`CTE`、`Strength` 和 `Transmittance(400)` 在不同划分间的波动都比较大（比如 `CTE` 最好的描述符模型 5 个种子跨度为 `0.355 ~ 0.882`）。
3. **描述符预处理顺序**：原仓库的 `data_process.py` 是在划分训练/测试集之前对整张表做归一化、相关性筛选和 `RidgeCV` 特征选择的。复现时把归一化移回了训练集内部，但特征列沿用了原来的结果，这可能会让描述符模型显得稍微乐观一点。
4. **PPO 训练后期的生成多样性偏低**：按原文奖励公式跑 100 轮 PPO，有效分子比例能升到 `100%`，但后期重复度比较高——第 40 轮 1,000 次采样有 `899` 个不重复分子，到第 80 轮降到 `56` 个，第 100 轮只剩 **`8` 个（0.8%）**，基本集中在同一类结构附近。翻看 `env.py` 发现每步拼出多个候选时会直接取打分最高的一个，加上代理模型本身有一定误差，策略比较容易收束到少数打分偏高的片段上。
5. **用全原子 MD 试算 `TOP1_PPO` 的结果**：第 100 轮排名第一的 `TOP1_PPO` 经 2D 模型预测 `Tg = 409.3 °C`、`CTE = 5.90 ppm/K`。用 `10 链 × DP=20`（7,020 原子）PCFF+AM1-BCC 跑完无定形降温模拟后，MD 算出的 $T_g = 381.3\ ^\circ\text{C}$、密度 `1.404 g/cm³` 确实偏高，但各向同性 CLTE 为 **`48.9 ppm/K`**，和 Kapton（`46.8 ppm/K`）等常见基准差不多。这里既可能有 2D 模型外推到新结构时的误差，也和无定形三维模拟没有体现实际薄膜面内取向有关。

同时，我自己搭这套全原子 MD 流程也走过不少弯路（比如力场选型、醚键补丁过硬、官方 `pcff.frc` 联苯跨环二面角冲突、快降温高温段拉偏 $T_g$ 拟合、棒状度指标换用 `Rg/sqrt(Lc)`、超算降步长续跑等），目前这套 MD 方法本身也有一些局限（如部分刚性体系模拟 $T_g$ 偏低、各向同性盒子不好直接对应面内 CLTE），都在 [`docs/md_notes.md`](docs/md_notes.md) 里如实写了出来。

---

## 二、主要结果与图表

### 1. 四类 QSPR 模型 5 种子整组切分对比（共 80 次训练）
![4-Model 5-Seed QSPR Comparison](figures/qspr_4models_5seed_comparison.png)

| 性质 | 样本行数 / 独立组数 | AFP ($R^2$) | FraGAT ($R^2$) | Descriptors ($R^2$) | polyBERT ($R^2$) | RL 阶段选用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tg`** | 936 / 685 | 0.835 ± 0.063 | 0.626 ± 0.066 | 0.872 ± 0.056 | **0.877 ± 0.015** | `polyBERT` (5-seed) |
| **`CTE`** | 454 / 355 | 0.634 ± 0.178 | 0.568 ± 0.158 | **0.736 ± 0.216** | 0.617 ± 0.227 | `Descriptors` (5-seed) |
| **`Strength`** | 764 / 564 | 0.634 ± 0.061 | 0.587 ± 0.161 | 0.688 ± 0.053 | **0.698 ± 0.123** | `polyBERT` (5-seed) |
| **`Transmittance(400)`** | 389 / 305 | 0.337 ± 0.273 | 0.218 ± 0.538 | 0.478 ± 0.197 | **0.525 ± 0.182** | `polyBERT` (5-seed) |

### 2. RL_PPO 100 轮训练曲线与性质变化
![PPO Summary](figures/ppo_summary.png)
![PPO Property Evolution](figures/ppo_properties_evolution.png)

### 3. 全原子 MD 降温曲线（4 个经典聚酰亚胺 + `TOP1_PPO`）
![DP20 4 Anchors V(T)](figures/dp20_bcc_4anchors_vt.png)
![TOP1_PPO Cooling Curve](figures/top1_ppo_cooling_vt.png)

---

## 三、目录结构

```text
DAPiGen-Reproduction/
├── README.md                                  # 本页：总体情况、主要图表与目录说明
├── MANIFEST_SHA256.txt                        # 关键数据、汇总表与图表的 SHA256 校验值
├── docs/
│   ├── reproduction_notes.md                  # QSPR、RL_PPO 与 TOP1_PPO 验证的详细复现记录
│   └── md_notes.md                            # 全原子 MD 建模、调参踩坑与局限说明
├── figures/                                   # 8 张主要结果对比图
├── 01_qspr_and_rl_repro/                      # 整理后的 QSPR + RL_PPO 复现代码与输出
│   └── repro/
│       ├── data/                              # 原始数据集、特征表、碎片库与 SA 字典
│       ├── modules/                           # 依赖模块
│       ├── *_prediction_code/                 # AFP / FraGAT / Descriptors / polyBERT 训练脚本
│       ├── RL_PPO_code/                       # 随机基线与 100-epoch PPO 脚本
│       ├── compare_4qspr_5seed.py             # 80 组 QSPR 结果汇总作图脚本
│       └── outputs/                           # 指标 JSON/CSV、日志、采样快照与图（不含 .pt 权重）
└── 02_md_validation/                          # 全原子 MD 模拟脚本与数据（LAMMPS + PCFF/AM1-BCC）
    ├── code/                                  # 建链、PCFF 补丁、降温与分析脚本
    ├── data/                                  # 锚点清单、MD 汇总表与分子图
    ├── md_runs_dp8_pcff/                      # DP=8 四锚点降温数据与 LAMMPS 输入模板
    ├── md_runs_dp20_and_ff_compare/           # DP=20 四锚点结果及力场对比数据
    └── hpc_top1_ppo/                          # TOP1_PPO 超算 27 温阶降温数据与提交脚本
```

> 为了控制仓库体积（约 `34 MB`），没有上传 `.pt` 模型权重以及 LAMMPS 的二进制 `.restart` / 大轨迹文件；代码、原始数据、训练日志、指标表格、降温曲线 CSV 和图片都保留在对应目录下。

---

## 四、常用脚本运行方式

```bash
# 1) 重新汇总并绘制 4 模型 × 4 性质 × 5 种子对比图
export PYTHONPATH=$(pwd)/01_qspr_and_rl_repro
python 01_qspr_and_rl_repro/repro/compare_4qspr_5seed.py

# 2) 运行 RL_PPO 随机基线与 100-epoch 训练（需先准备好 5-seed QSPR 权重和本地 polyBERT）
python 01_qspr_and_rl_repro/repro/RL_PPO_code/run_random_baseline.py --episodes 500 --seed 2024 --device cuda
python 01_qspr_and_rl_repro/repro/RL_PPO_code/train_ppo_planb.py --epochs 100 --eval-every 10 --eval-episodes 1000 --seed 2024

# 3) 重新分析 MD 降温曲线并出图
python 02_md_validation/code/analyze_md_simple.py
```
