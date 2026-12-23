"""Plots for the Step 5 initialization scale sweep on the 6-layer MLP."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

runs = pd.read_csv(RESULTS / "init_scale_runs.csv")
summary = pd.read_csv(RESULTS / "init_scale_summary.csv")
scales = sorted(runs["scale"].unique())

# last available epoch for each (scale, seed): diverged runs stop at epoch 1
last = (runs.sort_values(["scale", "seed", "epoch"])
        .groupby(["scale", "seed"], as_index=False).tail(1))
diverged_scale = runs.groupby("scale")["diverged"].any().to_dict()
final = last.groupby("scale")["test_acc"].agg(["mean", "std"]).reset_index()
final["mean%"] = final["mean"] * 100
final["std%"] = final["std"] * 100

# 1) Final accuracy vs scale (log x)
fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=200)
normal = final[~final["scale"].map(diverged_scale)]
bad = final[final["scale"].map(diverged_scale)]
ax.errorbar(normal["scale"], normal["mean%"], yerr=normal["std%"],
            marker="o", capsize=5, lw=1.8, color="#2563EB", label="completed")
ax.errorbar(bad["scale"], bad["mean%"], yerr=bad["std%"],
            marker="X", capsize=5, lw=1.2, linestyle="none",
            color="#DC2626", label="diverged (NaN)")
for _, r in final.iterrows():
    ax.annotate(f"{r['mean%']:.1f}%", (r["scale"], r["mean%"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
ax.set_xscale("log")
ax.set_xticks(scales)
ax.set_xticklabels([f"{s:g}" for s in scales])
ax.set_xlabel(r"initialization scale  s  (std = s $\times$ $\sqrt{2/fan_{in}}$)")
ax.set_ylabel("final test accuracy (%)")
ax.set_title("Step 5: initialization scale sweep, 6-layer MLP (5 epochs, 3 seeds)")
ax.set_ylim(0, 108)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "step5_scale_final_accuracy.png")
plt.close(fig)

# 2) Accuracy curves over epochs
fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=200)
cmap = plt.get_cmap("viridis")
for i, s in enumerate(scales):
    sub = runs[runs["scale"] == s]
    g = sub.groupby("epoch")["test_acc"].agg(["mean", "std"]).reset_index()
    color = cmap(i / max(1, len(scales) - 1))
    ax.plot(g["epoch"], g["mean"] * 100, marker="o", color=color, label=f"s={s:g}")
    ax.fill_between(g["epoch"], (g["mean"] - g["std"]) * 100,
                    (g["mean"] + g["std"]) * 100, color=color, alpha=0.15)
ax.set_xlabel("epoch")
ax.set_ylabel("test accuracy (%)")
ax.set_title("Step 5: test accuracy across epochs by initialization scale (mean +/- std)")
ax.set_xticks(range(1, int(runs["epoch"].max()) + 1))
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, ncol=2)
ax.text(0.98, 0.05, "s=3 and s=10 diverged at epoch 1 (NaN loss)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#DC2626")
fig.tight_layout()
fig.savefig(OUT / "step5_scale_accuracy_curves.png")
plt.close(fig)

print("saved:", OUT / "step5_scale_final_accuracy.png")
print("saved:", OUT / "step5_scale_accuracy_curves.png")
