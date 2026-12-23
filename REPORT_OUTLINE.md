# ESTR2018 Final Report — 6 页主文框架（按报告实验编号）

> 官方要求：主文 10pt 字体、限 **6 页**（不含 references 和 appendix）；references 与 appendix 跟在主文后面、**不计页数**；appendix 要简短，只放主文放不下的补充数值结果。
> 可选模板：Overleaf 上的 NeurIPS 2026 模板（LaTeX）；Word 也可以。
> 实验编号按 `EXPERIMENTS_SUMMARY.md`：Exp1=梯度噪声+B*，Exp2=batch size，Exp3=lr×batch，Exp4=初始化，Exp5=toy（可选）。

## 页面分配（主文 6 页）

| 页 | 内容 |
|---|---|
| 1 | Title + Abstract + 1. Introduction |
| 2 | 2. Probability Background（公式 + 概念） |
| 3 | 3. Methodology + 实验总表（Exp 1–4） |
| 4 | 4.1 Experiment 1（梯度噪声 + B*） |
| 5 | 4.2 Experiment 2/3（batch size、lr×batch）+ 4.3 Experiment 4（初始化） |
| 6 | 4.4 Experiment 5（可选 toy）+ 5 Discussion + 6 Conclusion + 7 Future Work |

**Following the main text (not counted):**
- **References**
- **Appendix**（简短；只放额外数值结果，例如：Exp1 全部 B 的表格、Exp3 完整网格表、Exp4 每 epoch 表、Exp5 轨迹图；不要把正文论证搬到 appendix 里补）

如果正文内容太多，可以把 Exp5 整段移到 appendix，或者压缩成 Discussion 里的一句话；主文优先保证 Exp1 + Exp2/3 + Exp4 的完整性。

---

## 各节内容

### Title / Abstract（约 0.25 页）

- Title 建议：**Probability in Deep Learning: Measuring and Controlling Randomness in Neural Network Training**
- Authors：Chen Diagonal, Hau Wing Shing（ESTR2018）
- Abstract（120–150 词）：random init + mini-batch SGD；在 MNIST MLP 上做多组受控实验；核心结果：`noise² = C/B`、C 状态依赖、B* 106→778；初始化尺度 s≈1（He）最好；结论：随机性可测量、可指导参数选择。

### 1. Introduction（约 0.6–0.75 页）

- 背景：DL 训练依赖随机性（随机初始化、随机 mini-batch），但常被当成 trial-and-error。
- 问题：这些随机性的规律是什么？能否量化？如何指导参数选择？
- 目标与 contributions：
  1. 在真实 MLP 上验证 `noise² = C/B` 与无偏性；
  2. 估计 C 的状态依赖与临界 batch size B*；
  3. 系统比较 batch size、learning rate、初始化尺度；
  4. 用 toy 实验讨论噪声的潜在正面作用。

### 2. Probability Background（约 1 页）

- Mini-batch gradient：`g_B = (1/B) Σ ∇ℓ_i`，`E[g_B] = g`，`Var(g_B) = Σ/B`，`noise²(B) = C/B`，`C = tr(Σ)`，`B* = C/‖g‖²`。
- Monte Carlo、LLN、CLT。
- 初始化方差传播：ReLU 层 `Var(activation) ∝ fan_in · Var(w)`；He `Var(w)=2/fan_in`；Xavier `Var(w)=2/(fan_in+fan_out)`；`std = s·√(2/fan_in)`，s=1 为 He。
- 控制在 2–3 个编号公式，不超过半页。

### 3. Methodology（约 1 页）

- 数据：MNIST（60k/10k），标准化。
- 模型：Exp1–3、Exp4A 用 MLP 784-256-128；Exp4B 用 6 层 ×128。
- 优化：SGD；默认 lr=0.05、batch=64、5 epochs（Exp3 为网格设置）。
- 多种子：Exp2 用 5 seeds，Exp3/4 用 3 seeds，Exp5 用 500 seeds；固定 seed、CUDA deterministic。

**实验总表：**

| 报告编号 | 实验 | 变量 / 设置 | 主要指标 |
|---|---|---|---|
| Exp 1 | Gradient noise + B* | 固定 S=5000，200 batches/B，init & epoch1 | noise², C, B*, rel err |
| Exp 2 | Batch size | 16–256，5 seeds，5 epochs，lr=0.05 | test acc, loss |
| Exp 3 | LR × batch | 6 lr × 8 batch × 3 seeds × 10 epochs | test acc, divergence |
| Exp 4 | Initialization | 2 层 5 方案；6 层 scale sweep s=0.03–10 | test acc |
| Exp 5 | Toy SGD noise | 1D double-well，500 seeds，2000 steps | escape probability |

### 4. Results（约 2.2–2.4 页）

#### 4.1 Experiment 1: gradient noise and critical batch size（约 0.8 页）

- 图：`plots/exp1_init.png` / `plots/exp1_epoch1.png` 的 log-log 部分（或合并图）。
- 数字：init slope −0.9962, R²=0.9999, C=28.51, ‖g‖²=0.269, B*=105.8；epoch1 slope −0.9805, R²=0.9975, C=68.42, ‖g‖²=0.0879, B*=778.3。
- 无偏性：B=64 相对误差 8.3% → 24.9%，符合理论；CLT 直方图。
- 结论：`noise² ∝ 1/B`；C 状态依赖；B* 随训练上升。

#### 4.2 Experiment 2 & 3: batch size and learning rate（约 0.8 页）

- 图：`plots/step3_batch_size/step3_final_accuracy_bar.png`（小图）；`plots/step4_lr_batch/step4_heatmap_final_accuracy.png`（主图，NaN 用斜线标出）。
- 数字：
  - Exp 2（lr=0.05，5 epochs）：B=16 97.94% → B=256 95.55%；
  - Exp 3：best lr=0.1, B=32 = 98.19% ± 0.10；lr=1.0 基本发散；lr=0.5 小 batch 发散、大 batch 可训练；247/1440 行 NaN。
- 解读：lr 与 batch 有交互；固定 epochs 下大 batch 更新少、收敛慢。

#### 4.3 Experiment 4: initialization（约 0.6 页）

- 图：`plots/step5_init/scale_sweep/step5_scale_final_accuracy.png`。
- 数字：
  - Part A（2 层）：default/Xavier/He 97.6–97.8%；normal_large 9.8%（发散）；
  - Part B（6 层）：s=0.03/0.1 → 11.35%；s=0.3 → 94.92%；s=1 → 96.97%；s=3/10 → NaN。
- 解读：初始化是方差尺度问题，std 需匹配 1/√fan_in。

#### 4.4 Experiment 5 (optional): toy SGD noise（约 0.2–0.3 页）

- 图：`plots/step6_sgd_noise/step6_escape_probability.png`（可缩小）。
- 数字：B=4 逃逸 0.684；B≥16 ≤0.002；full-batch 0。
- 一句话：小 batch 噪声可能帮助跳出局部极小，但过小 batch 未必最好。

### 5. Discussion（约 0.3 页）

- 串起来：Exp1 测量噪声 → Exp2/3 看训练结果和 lr×batch 交互 → Exp4 看另一个随机源（初始化）的方差尺度 → Exp5 讨论噪声的正向作用。
- 核心信息：随机性不是 trial-and-error，而是有可测的 scaling law。

### 6. Conclusion（约 0.2 页）

- `noise² = C/B`；C 随训练变化；B* 106→778。
- 初始化尺度必须匹配 1/√fan_in，s≈1 最好。
- 概率把训练随机性变成可测量、可指导决策的量。

### 7. Future Work（约 0.2–0.3 页）

- 扩展 Exp1 到更多 epoch（0/1/3/5）并多 seed 估计 B* 轨迹与置信区间；
- 6 层网络上加 fixed-std / fan_in 对照；
- 相同方差下比较 Uniform vs Normal；
- 在 CNN/其他数据集验证；
- 扩展 toy 实验到真实 loss landscape。

### 8. References（主文后，不计页数）

建议 4–6 条：
1. Ruder (2016) arXiv:1609.04747
2. LeCun et al. (1998) Gradient-based learning applied to document recognition
3. Robbins & Monro (1951) A stochastic approximation method
4. Bottou & Bousquet (2008) The tradeoffs of large scale learning
5. He et al. (2015) Delving deep into rectifiers
6. Glorot & Bengio (2010) Understanding the difficulty of training deep feedforward neural networks
（可选）McCandlish et al. (2018) on gradient noise scale

### Appendix（主文后，不计页数，保持简短）

只放额外数值结果，不放新的主要论证。候选内容：

- **A.1** Exp1 完整数值表：每个 B 的 noise²、std、C_est、相对误差（init / epoch1）；
- **A.2** Exp3 完整 lr×batch 表（final accuracy mean/std + NaN 计数）；
- **A.3** Exp4 每 epoch 的 accuracy 表 / 额外曲线（normal_small 早期慢的曲线等）；
- **A.4** Exp5 toy 的额外轨迹图 / 参数说明（如正文只保留 escape probability 图）。

选择 1–2 项即可，避免 appendix 比正文还长。

---

## 图表清单

1. **Figure 1** — Exp1 log-log noise vs batch size
2. **Figure 2** — Exp3 lr×batch heatmap（+ 小图 Exp2 bar）
3. **Figure 3** — Exp4 scale sweep 倒 U
4. **Table 1** — 实验设置总表
5. （可选）Exp5 escape probability 小图

## 写作注意

- 用 verify / measure / confirm，不要写 prove；
- 所有数字带条件（lr、batch、epochs、seeds）；
- Exp3 的 NaN 发散单独说明；
- Exp2 与 Exp3 不重复展开：Exp3 网格已包含 batch 维度；
- B* 属于 Exp1 的衍生量；Exp5 只作补充/讨论。
