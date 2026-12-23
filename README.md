# ESTR2018 Project — Probability in Deep Learning

MNIST + PyTorch + small MLP + SGD, studying the randomness in weight
initialization and mini-batch SGD.

## Files

| File | Purpose |
|---|---|
| `train.py` | Refactored training utilities (`run_training`, `get_loaders`, `build_mlp`, `train_one_epoch`, `evaluate`) and standalone baseline CLI. |
| `exp1_gradient_noise.py` | Experiment 1: gradient noise vs batch size (`noise² = C/B`). Completed; see `EXP1_RESULTS.md`. |
| `exp_batch_size_accuracy.py` | Batch-size scan with repeated seeds (PROJECT_PLAN Step 3). Completed: 5 batch sizes × 5 seeds × 5 epochs at lr = 0.05. |
| `exp_lr_batch_grid.py` | Learning-rate × batch-size grid, 3 seeds × 10 epochs (PROJECT_PLAN Step 4; also covers Step 3). Completed. |
| `exp_init_analysis.py` | Step 5: initialization schemes (default, Xavier, He, normal_small, normal_large), 3 seeds × 5 epochs at lr=0.05, batch=64. Completed (results level). |
| `exp_init_scale_sweep.py` | Step 5 extended: initialization scale sweep (`std = s·√(2/fan_in)`, s=0.03…10) on a 6-layer ×128 MLP, 3 seeds × 5 epochs. Has a fast GPU-preload data path. Completed. |
| `exp_step6_toy_sgd.py` | Step 6: toy 1D loss with local/global minima; mini-batch SGD noise (variance C/B) vs escape probability. Completed. |
| `make_exp1_slides.py` | Builds the two Experiment-1 slides. |
| `env_check.py` | Prints PyTorch / CUDA availability. |
| `results/` | All CSV/JSON/NPZ outputs. |
| `plots/` | Figures and slide previews. |
| `plots/step3_batch_size/` | Step 3 figures: final-accuracy bar, accuracy curves, loss curves (+ `plot_step3.py`). |
| `plots/step4_lr_batch/` | Step 4 figures: heatmap, accuracy vs lr, accuracy vs batch, epoch curves for B=8/64/1024 (+ `plot_step4.py`). |
| `plots/step5_init/` | Step 5 figures: final-accuracy bar, accuracy curves, loss curves (+ `plot_step5.py`). |
| `plots/step5_init/scale_sweep/` | Scale-sweep figures: final accuracy vs scale, accuracy curves (+ `plot_scale_sweep.py`). |
| `plots/step6_sgd_noise/` | Step 6 figures: loss landscape, escape probability vs batch size, example trajectories (+ `plot_step6.py`). |
| `ESTR2018_presentation.pptx/.docx/.pdf` | Presentation files. |

`estr2018_project/` is the friend's original working copy left as backup
(it also keeps `old_train.py`, `old_exp1_gradient_noise.py`, `results_old/`,
and a duplicate partial `lr_batch_runs - 複製.csv`). It can be deleted once
everything here is confirmed.

## Mapping to PROJECT_PLAN.md

| PROJECT_PLAN | Status | Files |
|---|---|---|
| Step 1 baseline | done | `train.py`, `results/step1_*.csv` |
| Step 2 seed distribution | partially covered (3 seeds, not 5; no standalone fixed-config run) | `results/lr_batch_runs.csv` |
| Step 3 batch-size scan | data complete (5 seeds); figures not made | `exp_batch_size_accuracy.py`, `results/batch_accuracy_runs.csv`, `results/batch_accuracy_summary.csv` |
| Step 4 learning-rate scan | done as a grid; figures not made | `exp_lr_batch_grid.py`, `results/lr_batch_summary.csv` |
| Step 5 initialization analysis | done (results level, 3 seeds; no layer-wise variance) | `exp_init_analysis.py`, `results/init_runs.csv`, `results/init_summary.csv`, `plots/step5_init/` |
| Step 6 SGD-noise toy experiment | done (toy 1D loss) | `exp_step6_toy_sgd.py`, `results/step6_toy_*.csv/npz`, `plots/step6_sgd_noise/` |

So the two new experiments are the first two core sweeps after the baseline:
**batch size** and **learning rate** (the grid also re-covers batch size).

## Run

```bash
python env_check.py
python train.py --seed 0 --batch-size 64 --lr 0.1 --epochs 5

# Experiment 1 (gradient noise)
python exp1_gradient_noise.py
python exp1_gradient_noise.py --device cpu --warmup-epochs 1

# Batch-size accuracy sweep (Step 3, completed)
python exp_batch_size_accuracy.py --epochs 5 --runs 5

# Learning-rate x batch-size grid (completed; ~6.3 h CPU)
python exp_lr_batch_grid.py
```

All scripts default to `--out-dir ./results` and `--data-dir ./data`.

## Results included

- `results/exp1_*.csv/json/npz` — Experiment 1 (gradient noise).
- `results/batch_accuracy_runs.csv` — Step 3 complete: 125 rows (5 batch sizes × 5 seeds × 5 epochs, lr = 0.05).
  Seeds 0–2 are taken from the grid experiment (`lr_batch_runs.csv`, CPU); seeds 3–4 were run on GPU.
  Accuracy/loss are comparable; the `epoch_time_sec` column mixes CPU and GPU timings.
- `results/batch_accuracy_summary.csv` — 25 rows: mean/std per (batch, epoch), 5 runs each.
- `results/batch_accuracy_runs_test.csv` — earlier 5-epoch test run (batch 8, seed 0, lr = 0.01).
- `results/archive/batch_accuracy_runs_partial.csv` — earlier interrupted run (2 rows).
- `results/lr_batch_runs.csv` — 1,440 rows: 6 lr × 8 batch × 3 seeds × 10 epochs.
- `results/lr_batch_summary.csv` — 480 rows: mean/std per (lr, batch, epoch).

Notes:
- Step 3 final (epoch 5, mean ± std over 5 seeds): B=16 97.94% ± 0.10, B=32 97.88% ± 0.11,
  B=64 97.78% ± 0.06, B=128 97.04% ± 0.05, B=256 95.55% ± 0.17.
- In `lr_batch_runs.csv`, 247 / 1,440 epoch rows have `NaN` losses (diverged runs at
  high learning rates, e.g. lr = 1.0 and lr = 0.5 with small batches). They are
  included in `lr_batch_summary.csv`; filter or mark them separately before plotting.
