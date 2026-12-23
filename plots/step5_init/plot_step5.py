"""Plots for Step 5: initialization-scheme experiment (3 seeds, 5 epochs)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

runs = pd.read_csv(RESULTS / "init_runs.csv")
summary = pd.read_csv(RESULTS / "init_summary.csv")

order = ["default", "xavier", "he", "normal_small", "normal_large"]
labels = {
    "default": "default (PyTorch)",
    "xavier": "Xavier",
    "he": "He",
    "normal_small": "Normal std=0.01",
    "normal_large": "Normal std=1.0",
}
colors = {
    "default": "#2563EB",
    "xavier": "#0891B2",
    "he": "#16A34A",
    "normal_small": "#EA580C",
    "normal_large": "#DC2626",
}

# 1) Final accuracy bar chart (mean +/- std, 3 seeds, with seed points)
final = summary[summary["epoch"] == summary["epoch"].max()].set_index("scheme").loc[order].reset_index()
raw_final = runs[runs["epoch"] == runs["epoch"].max()]
x = np.arange(len(final))

fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=200)
ax.bar(x, final["mean_test_acc_percent"], yerr=final["std_test_acc_percent"],
       capsize=5, color=[colors[s] for s in final["scheme"]],
       edgecolor="black", linewidth=0.6, alpha=0.9, zorder=2)
for i, s in enumerate(final["scheme"]):
    vals = raw_final[raw_final["scheme"] == s]["test_acc"].to_numpy() * 100
    jitter = np.linspace(-0.08, 0.08, len(vals))
    ax.scatter(np.full(len(vals), i) + jitter, vals, s=18, color="black", zorder=3)
    ax.text(i, final["mean_test_acc_percent"].iloc[i] + 3.0,
            f"{final['mean_test_acc_percent'].iloc[i]:.2f}%",
            ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([labels[s] for s in final["scheme"]], fontsize=9)
ax.set_ylabel("test accuracy (%)")
ax.set_ylim(0, 108)
ax.set_title("Step 5: final test accuracy vs initialization (epoch 5, 3 seeds)")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "step5_init_final_accuracy_bar.png")
plt.close(fig)

# 2) Test accuracy curves vs epoch
fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=200)
for s in order:
    sub = runs[runs["scheme"] == s]
    g = sub.groupby("epoch")["test_acc"].agg(["mean", "std"])
    ax.plot(g.index, g["mean"] * 100, marker="o", color=colors[s], label=labels[s])
    ax.fill_between(g.index, (g["mean"] - g["std"]) * 100, (g["mean"] + g["std"]) * 100,
                    color=colors[s], alpha=0.15)
ax.set_xlabel("epoch")
ax.set_ylabel("test accuracy (%)")
ax.set_title("Step 5: test accuracy across epochs by initialization (mean +/- std, 3 seeds)")
ax.set_xticks(range(1, int(runs["epoch"].max()) + 1))
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "step5_init_accuracy_curves.png")
plt.close(fig)

# 3) Test loss curves (normal_large diverged with NaN -> excluded)
fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=200)
for s in order:
    sub = runs[runs["scheme"] == s]
    sub = sub[np.isfinite(sub["test_loss"].astype(float))]
    if sub.empty:
        continue
    g = sub.groupby("epoch")["test_loss"].agg(["mean", "std"])
    ax.plot(g.index, g["mean"], marker="o", color=colors[s], label=labels[s])
    ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                    color=colors[s], alpha=0.15)
ax.set_xlabel("epoch")
ax.set_ylabel("test loss")
ax.set_title("Step 5: test loss across epochs by initialization (mean +/- std, 3 seeds)")
ax.set_xticks(range(1, int(runs["epoch"].max()) + 1))
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
ax.text(0.98, 0.95, "normal_large (std=1.0) diverged: NaN loss, omitted",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#DC2626")
fig.tight_layout()
fig.savefig(OUT / "step5_init_loss_curves.png")
plt.close(fig)

print("saved plots in", OUT)
