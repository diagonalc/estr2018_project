"""Plots for Step 3: batch-size accuracy sweep (lr=0.05, 5 seeds, 5 epochs)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

runs = pd.read_csv(RESULTS / "batch_accuracy_runs.csv")
summary = pd.read_csv(RESULTS / "batch_accuracy_summary.csv")
batches = sorted(runs["batch_size"].unique())
colors = plt.get_cmap("viridis")(np.linspace(0.1, 0.85, len(batches)))
color_map = dict(zip(batches, colors))

# 1) Final accuracy bar chart (mean +/- std over 5 seeds, with seed points)
final = summary[summary["epoch"] == summary["epoch"].max()].sort_values("batch_size")
raw_final = runs[runs["epoch"] == runs["epoch"].max()]
x = np.arange(len(final))

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
bars = ax.bar(x, final["mean_test_acc_percent"], yerr=final["std_test_acc_percent"],
              capsize=5, color=[color_map[b] for b in final["batch_size"]],
              edgecolor="black", linewidth=0.6, alpha=0.9, zorder=2)
for i, b in enumerate(final["batch_size"]):
    vals = raw_final[raw_final["batch_size"] == b]["test_acc"].to_numpy() * 100
    jitter = np.linspace(-0.10, 0.10, len(vals))
    ax.scatter(np.full(len(vals), i) + jitter, vals, s=16, color="black", zorder=3)
    ax.text(i, final["mean_test_acc_percent"].iloc[i] + final["std_test_acc_percent"].iloc[i] + 0.08,
            f"{final['mean_test_acc_percent'].iloc[i]:.2f}%", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels([str(b) for b in final["batch_size"]])
ax.set_xlabel("batch size")
ax.set_ylabel("test accuracy (%)")
ax.set_title("Step 3: final test accuracy vs batch size (lr=0.05, epoch 5, 5 seeds)")
lo = raw_final["test_acc"].min() * 100 - 0.6
hi = raw_final["test_acc"].max() * 100 + 0.7
ax.set_ylim(lo, hi)
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "step3_final_accuracy_bar.png")
plt.close(fig)

# 2) Test accuracy curves vs epoch (mean +/- std band)
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
for b in batches:
    sub = runs[runs["batch_size"] == b]
    g = sub.groupby("epoch")["test_acc"].agg(["mean", "std"])
    ax.plot(g.index, g["mean"] * 100, marker="o", color=color_map[b], label=f"B={b}")
    ax.fill_between(g.index, (g["mean"] - g["std"]) * 100, (g["mean"] + g["std"]) * 100,
                    color=color_map[b], alpha=0.15)
ax.set_xlabel("epoch")
ax.set_ylabel("test accuracy (%)")
ax.set_title("Step 3: test accuracy across epochs (mean +/- std, 5 seeds)")
ax.set_xticks(range(1, int(runs["epoch"].max()) + 1))
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "step3_accuracy_curves.png")
plt.close(fig)

# 3) Test loss curves vs epoch (mean +/- std band)
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
for b in batches:
    sub = runs[runs["batch_size"] == b]
    g = sub.groupby("epoch")["test_loss"].agg(["mean", "std"])
    ax.plot(g.index, g["mean"], marker="o", color=color_map[b], label=f"B={b}")
    ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                    color=color_map[b], alpha=0.15)
ax.set_xlabel("epoch")
ax.set_ylabel("test loss")
ax.set_title("Step 3: test loss across epochs (mean +/- std, 5 seeds)")
ax.set_xticks(range(1, int(runs["epoch"].max()) + 1))
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "step3_loss_curves.png")
plt.close(fig)

print("saved:", OUT / "step3_final_accuracy_bar.png")
print("saved:", OUT / "step3_accuracy_curves.png")
print("saved:", OUT / "step3_loss_curves.png")
