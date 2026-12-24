# Murcko 骨架整组划分备份

这里备份了按 **Murcko 骨架整组划分**（`--group-by murcko`，三集合 0 重叠）跑出的 4 个性质 AFP 结果和对应代码快照。  
主目录 `repro/outputs/AFP/` 目前仅保留 `out_run/`（作者原随机划分基线）和 `out_group_formula_value/`（异构体去重整组划分）。

## 结果速览（Test R² / RMSE）

| 性质 | Random | Group `formula+y`（主目录保留） | Group `Murcko`（本目录备份） |
| :--- | :---: | :---: | :---: |
| `tg` | 0.9207 / 16.750 | 0.7929 / 26.301 | 0.8853 / 22.803 |
| `cte` | 0.8092 / 9.313 | 0.6424 / 13.280 | 0.6090 / 12.590 |
| `strength` | 0.7467 / 28.142 | 0.5807 / 32.778 | 0.6556 / 32.177 |
| `transmittance(400)` | 0.8830 / 7.288 | 0.3755 / 18.257 | 0.4683 / 13.354 |

- `code/`：`group_splitter.py` 与 4 个 `run_*_afp_group.py` 的备份副本
- `results/`：4 个性质对应的 `out_group_murcko/`（权重、scaler、CSV、图、metrics JSON）
