"""Plots for Step 4: learning-rate x batch-size grid (3 seeds, 10 epochs)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

runs = pd.read_csv(RESULTS / "lr_batch_runs.csv")
n_epochs = int(runs["epoch"].max())
last = runs[runs["epoch"] == n_epochs].copy()

lrs = sorted(runs["learning_rate"].unique())
batches = sorted(runs["batch_size"].unique())

last["diverged"] = last[["train_loss", "test_loss"]].isna().any(axis=1)
acc = last.pivot_table(index="batch_size", columns="learning_rate",
                       values="test_acc", aggfunc="mean") * 100
div = last.pivot_table(index="batch_size", columns="learning_rate",
                       values="diverged", aggfunc="sum", fill_value=0)

# 1) Heatmap: final test accuracy (mean over seeds), diverged cells hatched
fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=200)
im = ax.imshow(acc.values, aspect="auto", cmap="viridis", origin="lower",
               vmin=0, vmax=100)
ax.set_xticks(range(len(lrs)))
ax.set_xticklabels([f"{lr:g}" for lr in lrs])
ax.set_yticks(range(len(batches)))
ax.set_yticklabels([str(b) for b in batches])
ax.set_xlabel("learning rate")
ax.set_ylabel("batch size")
ax.set_title(f"Step 4: final test accuracy at epoch {n_epochs} (mean of 3 seeds)")

for i, b in enumerate(batches):
    for j, lr in enumerate(lrs):
        val = acc.loc[b, lr]
        n_bad = int(div.loc[b, lr])
        txt = f"{val:.1f}"
        if n_bad > 0:
            txt += f"\n({n_bad}/3 NaN)"
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="none",
                                   edgecolor="white", hatch="///", linewidth=0))
        ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                color="white" if val < 55 else "black")

fig.colorbar(im, ax=ax, label="test accuracy (%)")
fig.tight_layout()
fig.savefig(OUT / "step4_heatmap_final_accuracy.png")
plt.close(fig)

# 2) Final accuracy vs learning rate (one line per batch size)
fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
cols = plt.get_cmap("viridis")(np.linspace(0.1, 0.85, len(batches)))
for b, c in zip(batches, cols):
    ys = [acc.loc[b, lr] for lr in lrs]
    ax.plot(lrs, ys, marker="o", color=c, label=f"B={b}")
ax.set_xscale("log")
ax.set_xticks(lrs)
ax.set_xticklabels([f"{lr:g}" for lr in lrs])
ax.set_xlabel("learning rate (log scale)")
ax.set_ylabel("final test accuracy (%)")
ax.set_title(f"Step 4: final test accuracy vs learning rate (epoch {n_epochs}, 3 seeds)")
ax.set_ylim(0, 100)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=7.5, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "step4_accuracy_vs_lr.png")
plt.close(fig)

# 3) Final accuracy vs batch size (one line per learning rate)
fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
cols = plt.get_cmap("tab10")(np.linspace(0, 1, len(lrs)))
for lr, c in zip(lrs, cols):
    ys = [acc.loc[b, lr] for b in batches]
    ax.plot(batches, ys, marker="o", color=c, label=f"lr={lr:g}")
ax.set_xscale("log", base=2)
ax.set_xticks(batches)
ax.set_xticklabels([str(b) for b in batches])
ax.set_xlabel("batch size (log scale)")
ax.set_ylabel("final test accuracy (%)")
ax.set_title(f"Step 4: final test accuracy vs batch size (epoch {n_epochs}, 3 seeds)")
ax.set_ylim(0, 100)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "step4_accuracy_vs_batch.png")
plt.close(fig)

# 4) Accuracy curves over epochs for selected fixed batch sizes (one line per lr)
for b in [8, 64, 1024]:
    sub = runs[runs["batch_size"] == b]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    for lr, c in zip(lrs, plt.get_cmap("tab10")(np.linspace(0, 1, len(lrs)))):
        s = sub[sub["learning_rate"] == lr]
        g = s.groupby("epoch")["test_acc"].agg(["mean", "std"])
        ax.plot(g.index, g["mean"] * 100, marker="o", color=c, label=f"lr={lr:g}")
        ax.fill_between(g.index, (g["mean"] - g["std"]) * 100,
                        (g["mean"] + g["std"]) * 100, color=c, alpha=0.12)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"Step 4: test accuracy vs epoch at batch size {b} (3 seeds)")
    ax.set_xticks(range(1, n_epochs + 1))
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / f"step4_accuracy_epochs_bs{b}.png")
    plt.close(fig)

print("saved plots in", OUT)
