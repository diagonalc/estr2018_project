# 实验总览（按最终报告中的实验编号）

> 项目：Probability in Deep Learning（ESTR2018）
> 这里**按最终报告会出现的实验来编号**，不再按 PROJECT_PLAN 的 Step 编号。
> - Step 1 baseline 属于实验设置，不单独算一个实验；
> - Step 2（多种子重复）已经并入所有实验，不单独算一个实验；
> - Step 3 / 4 / 5 / 6 对应下面的 Experiment 2 / 3 / 4 / 5。

| 报告编号 | 实验内容 | 对应 PROJECT_PLAN | 脚本 | 结果 | 图 |
|---|---|---|---|---|---|
| **Experiment 1** | 梯度噪声 + 临界 batch size B* | 实验 1 + B*（与 Step 3/6 相关） | `exp1_gradient_noise.py` | `results/exp1_*` | `plots/exp1_*.png` |
| **Experiment 2** | Batch size 对训练结果的影响 | Step 3 | `exp_batch_size_accuracy.py` | `results/batch_accuracy_*` | `plots/step3_batch_size/` |
| **Experiment 3** | Learning rate × batch size 网格 | Step 4 | `exp_lr_batch_grid.py` | `results/lr_batch_*` | `plots/step4_lr_batch/` |
| **Experiment 4** | 初始化：方案 + 尺度扫描 | Step 5 | `exp_init_analysis.py`、`exp_init_scale_sweep.py` | `results/init_*`、`results/init_scale_*` | `plots/step5_init/` |
| **Experiment 5**（可选） | SGD 噪声跳出局部极小（toy） | Step 6 | `exp_step6_toy_sgd.py` | `results/step6_toy_*` | `plots/step6_sgd_noise/` |

---

## Experiment 1 — 梯度噪声与临界 batch size B*

**对应**：我们之前叫“实验 1”的 gradient noise；B* 是同一份数据的衍生量，不单独开实验。

**干啥**：验证 mini-batch 梯度相对全梯度的噪声是否满足 `noise²(B) = C/B`，测量 C 的状态依赖，并由此得到 B*。

**咋做**：
- 固定 5000 张训练图的子集 S，固定模型参数（不更新）；
- 在 S 上算全梯度 g；
- 对 B ∈ {8, 16, 32, 64, 128, 256, 512}，从 S 有放回随机抽 200 个 batch，计算 `‖g_B − g‖²` 的平均值；
- 做 log-log 拟合（slope、R²），并由截距得 C，再由 `B* = C/‖g‖²` 计算 B*；
- 分别测初始化后（init）和训练 1 epoch 后（epoch1）；
- B=64 时取一个梯度坐标做 200 次抽样的直方图，检查是否近似正态。

**结果**：

| 阶段 | log-log 斜率 | R² | C | ‖g‖² | B* |
|---|---:|---:|---:|---:|---:|
| init | −0.9962 | 0.99991 | 28.51 | 0.2694 | 105.8 |
| epoch1 | −0.9805 | 0.99746 | 68.42 | 0.0879 | 778.3 |

- 斜率 ≈ −1 → `noise² ∝ 1/B`；batch ×4 → 标准差 ÷2；
- 200 个 batch 的平均梯度接近 g；相对误差 init 8.3% @ B=64，epoch1 24.9%，符合 `noise_std/(‖g‖√200)`；
- 训练 1 epoch 后 C 变大、信号变小，因此 B* 从约 106 升到 778；
- 直方图近似钟形，全梯度落在分布中心附近。

---

## Experiment 2 — Batch size 对训练结果的影响

**对应**：PROJECT_PLAN Step 3。

**干啥**：固定其他设置，只改变 batch size，比较最终 test accuracy、loss 曲线和 seed 波动。

**咋做**：
- MLP 784-256-128，SGD，lr=0.05，5 epochs；
- batch size ∈ {16, 32, 64, 128, 256}；
- 每个 batch size 跑 5 个 seed（0–4）；
- 记录每个 epoch 的 train/test loss、test accuracy。

**结果（epoch 5，mean ± std，5 seeds）**：

| batch size | test accuracy |
|---:|---:|
| 16 | 97.94% ± 0.10 |
| 32 | 97.88% ± 0.11 |
| 64 | 97.78% ± 0.06 |
| 128 | 97.04% ± 0.05 |
| 256 | 95.55% ± 0.17 |

- 固定 5 epochs、lr=0.05 时，小 batch 准确率更高、收敛更快（每 epoch 更新次数更多）；
- 大 batch 更新次数少，5 epochs 内还没追平。

---

## Experiment 3 — Learning rate × batch size 网格

**对应**：PROJECT_PLAN Step 4。

**干啥**：同时改变 learning rate 和 batch size，观察交互作用以及发散边界。

**咋做**：
- lr ∈ {0.005, 0.01, 0.05, 0.1, 0.5, 1.0}；
- batch size ∈ {8, 16, 32, 64, 128, 256, 512, 1024}；
- 3 seeds（0–2），10 epochs；
- 共 6 × 8 × 3 = 144 次训练，1440 行 epoch 记录。

**结果**：
- 最好：**lr=0.1, batch=32 → 98.19% ± 0.10**；
- 次好：lr=0.05 batch=32（98.11%）、lr=0.1 batch=64（98.11%）、lr=0.05 batch=16（98.11%）；
- lr=1.0 几乎全部失败（9.8–20.2%，NaN loss）；
- lr=0.5 在小 batch（8/16/32）发散，大 batch（128）可到 98.01% —— 大 batch 能容忍更大 lr；
- lr=0.005/0.01 在 10 epochs 内欠拟合；
- 1440 行中 247 行 loss 为 NaN（集中在高 lr）；`step4_heatmap_final_accuracy.png` 中用斜线标出。

---

## Experiment 4 — 初始化：方案 + 尺度扫描

**对应**：PROJECT_PLAN Step 5。

**干啥**：看不同的初始权重方案和尺度如何影响训练；核心是“权重 std 必须按 fan_in 缩放”。

### Part A — 5 种初始化方案（2 层 MLP）

**咋做**：lr=0.05、batch=64、5 epochs、3 seeds；bias 保持默认，只改权重；
方案：default（PyTorch Uniform）、Xavier、He、normal_small（固定 std=0.01）、normal_large（固定 std=1.0）。

**结果（epoch 5）**：

| 方案 | test accuracy |
|---|---:|
| default | 97.82% ± 0.02 |
| Xavier | 97.67% ± 0.12 |
| He | 97.63% ± 0.17 |
| normal_small | 97.49% ± 0.11 |
| normal_large | 9.80%（NaN，发散） |

- 合理方案差别很小；固定大尺度直接发散；固定小尺度前期更慢。

### Part B — 尺度扫描（6 层 ×128 MLP）

**咋做**：`std = s × √(2/fan_in)`，分布固定 Normal；s ∈ {0.03, 0.1, 0.3, 1.0, 3.0, 10.0}；s=1 即 He；lr=0.05、batch=64、5 epochs、3 seeds。

**结果（epoch 5）**：

| s | 相对 He 方差 | test accuracy |
|---:|---:|---:|
| 0.03 | 0.0009× | 11.35% |
| 0.1 | 0.01× | 11.35% |
| 0.3 | 0.09× | 94.92% ± 0.55 |
| 1.0 (He) | 1× | 96.97% ± 0.71 |
| 3.0 | 9× | 9.80%（epoch 1 NaN） |
| 10.0 | 100× | 9.80%（epoch 1 NaN） |

- 明显倒 U：太小 → 学不动；s≈1 → 最好；太大 → 发散；
- 结论：初始化是方差尺度问题，std 需要与 1/√fan_in 匹配。

---

## Experiment 5（可选）— SGD 噪声与局部极小（toy）

**对应**：PROJECT_PLAN Step 6。

**干啥**：用一维 toy loss 看 mini-batch 噪声是否帮助跳出局部极小。属于补充/讨论，不是主线。

**咋做**：
- `L(θ) = 0.2(θ²−1)² − 0.06θ`（局部极小 −0.96，全局极小 +1.04，barrier −0.075）；
- 构造样本级 loss 使每 batch 梯度噪声方差 = C/B（C=10）；
- 从局部极小出发，η=0.05，2000 steps，每个 batch size 跑 500 seeds；
- 最终 θ > 0.2 记为逃逸；batch sizes 1…64 + full-batch 对照。

**结果（escape probability）**：

| batch size | escape probability | 95% CI |
|---:|---:|---:|
| 1 | 0.538 | [0.494, 0.581] |
| 2 | 0.636 | [0.593, 0.677] |
| 4 | **0.684** | [0.642, 0.723] |
| 8 | 0.170 | [0.140, 0.205] |
| 16 | 0.002 | [0.0003, 0.011] |
| 32 | 0.000 | — |
| 64 | 0.000 | — |
| full-batch | 0.000 | — |

- 小 batch 噪声明显提高逃逸概率；中等噪声（B=4）最高；大 batch/full-batch 卡在局部极小；
- 只是 toy 机制说明，不能当作 MNIST 上的直接结论。

---

## 汇总：报告里建议怎么用

- **主线实验**：Experiment 1（梯度噪声 + B*）、Experiment 3（lr×batch）、Experiment 4（初始化尺度）；
- **辅助**：Experiment 2（batch size 扫描）可与 Experiment 3 合并讨论；
- **可选/讨论**：Experiment 5（toy 噪声）放一小段或 Future Work；
- **不单独算实验**：baseline（实验设置）和 Step 2 多种子（已嵌入所有实验）。
