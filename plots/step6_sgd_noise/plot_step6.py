"""Plots for Step 6: toy SGD noise experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

summary = pd.read_csv(RESULTS / "step6_toy_summary.csv")
traj = np.load(RESULTS / "step6_toy_trajectories.npz")

A, B_COEF = 0.2, 0.06


def loss(theta):
    return A * (theta ** 2 - 1) ** 2 - B_COEF * theta


# 1) Loss landscape
roots = traj["stationary_points"]
theta = np.linspace(-1.5, 1.6, 500)
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
ax.plot(theta, loss(theta), color="#1F2937", lw=2)
names = ["local min", "barrier", "global min"]
colors = ["#EA580C", "#6B7280", "#16A34A"]
for x, name, c in zip(roots, names, colors):
    ax.scatter([x], [loss(x)], s=55, color=c, zorder=4)
    ax.annotate(f"{name}\nθ={x:.2f}, L={loss(x):.2f}", (x, loss(x)),
                textcoords="offset points", xytext=(0, 12 if name != "barrier" else -30),
                ha="center", fontsize=8, color=c)
ax.axvline(float(traj["theta0"]), color="#EA580C", ls=":", lw=1.2)
ax.scatter([float(traj["theta0"])], [loss(float(traj["theta0"]))], marker="x",
           color="#EA580C", zorder=5)
ax.set_xlabel("parameter θ")
ax.set_ylabel("loss L(θ)")
ax.set_title("Step 6 toy loss: L(θ) = 0.2(θ² − 1)² − 0.06θ")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "step6_loss_landscape.png")
plt.close(fig)

# 2) Escape probability vs batch size
labels = [str(x) for x in summary["batch_size"]]
x = np.arange(len(labels))
p = summary["escape_prob"].to_numpy()
lo = summary["ci_low"].to_numpy()
hi = summary["ci_high"].to_numpy()
yerr = np.vstack([p - lo, hi - p])
bar_colors = ["#2563EB" if s != "full" else "#6B7280" for s in summary["batch_size"]]

fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
ax.bar(x, p, yerr=yerr, capsize=4, color=bar_colors, edgecolor="black",
       linewidth=0.5, alpha=0.9)
for i, v in enumerate(p):
    ax.text(i, min(1.03, hi[i] + 0.03), f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlabel("batch size B  (full = full-batch, no noise)")
ax.set_ylabel("escape probability")
ax.set_ylim(0, 1.08)
ax.set_title("Step 6: probability of escaping the local minimum (500 seeds)")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "step6_escape_probability.png")
plt.close(fig)

# 3) Example trajectories: B=4 vs full-batch
steps = traj["traj_4"].shape[1]
t = np.arange(steps)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=200, sharey=True)
for ax, key, title, color in [
    (axes[0], "traj_4", "B = 4 (small batch, noisy)", "#2563EB"),
    (axes[1], "traj_full", "full-batch (no noise)", "#6B7280"),
]:
    arr = traj[key][:6]
    for i in range(arr.shape[0]):
        ax.plot(t, arr[i], lw=1.0, color=color, alpha=0.65)
    ax.axhline(0.2, color="#16A34A", ls="--", lw=1.0)
    ax.axhline(float(traj["theta0"]), color="#EA580C", ls=":", lw=1.0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("step")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("θ")
axes[0].text(0.02, 0.95, "dashed: escape threshold θ=0.2\nstart: local minimum",
             transform=axes[0].transAxes, va="top", fontsize=8)
fig.suptitle("Step 6: example SGD trajectories (first 6 seeds)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "step6_example_trajectories.png")
plt.close(fig)

print("saved plots in", OUT)
