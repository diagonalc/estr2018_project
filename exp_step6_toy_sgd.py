"""Step 6: toy SGD-noise experiment on a loss with two minima.

Loss:        L(theta) = a (theta^2 - 1)^2 - b theta,   a=0.2, b=0.06
Derivative:  L'(theta) = 4 a theta (theta^2 - 1) - b
It has a local minimum near theta ~ -0.96 (higher loss) and a global minimum
near theta ~ +1.04 (lower loss), separated by a barrier near theta ~ -0.075.

We simulate mini-batch SGD using a toy dataset of per-sample losses
    L_i(theta) = a (theta^2 - 1)^2 - c_i theta,
where half of the samples have c_i = b + sqrt(C) and half have b - sqrt(C).
Then E[c_i] = b (so the full gradient is the toy loss above) and
Var(mean c_i in a batch of size B) = C / B, matching Experiment 1:
gradient noise variance = C / B.

For each batch size B we run many seeds from the local minimum and measure
how often the trajectory escapes to the global minimum (final theta > 0.2).
"""
import argparse
import csv
import math
import os

import numpy as np

A = 0.2
B_COEF = 0.06
C_NOISE = 10.0
THETA_ESCAPE = 0.2


def loss(theta):
    return A * (theta ** 2 - 1) ** 2 - B_COEF * theta


def grad(theta):
    return 4 * A * theta * (theta ** 2 - 1) - B_COEF


def stationary_points():
    roots = np.roots([4 * A, 0.0, -4 * A, -B_COEF])
    real = np.sort(roots[np.isreal(roots)].real)
    return real  # local min, barrier, global min


def wilson_ci(p, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z / den * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def simulate(B, theta0, eta, steps, n_seeds, seed, keep=20):
    """Return final theta, escaped flag, and trajectories for first keep seeds."""
    rng = np.random.default_rng(seed)
    theta = np.full(n_seeds, theta0, dtype=np.float64)
    traj = np.empty((steps + 1, keep), dtype=np.float64)
    traj[0] = theta[:keep]
    noise_scale = math.sqrt(C_NOISE)
    for t in range(1, steps + 1):
        if B is None:  # full-batch gradient: no sampling noise
            theta = theta - eta * grad(theta)
        else:
            k = rng.binomial(B, 0.5, size=n_seeds)
            noise = noise_scale * (2.0 * k / B - 1.0)
            theta = theta - eta * (grad(theta) - noise)
        traj[t] = theta[:keep]
    escaped = theta > THETA_ESCAPE
    return theta, escaped, traj.T  # traj: (keep, steps+1)


def main():
    p = argparse.ArgumentParser(description="Step 6: SGD noise toy experiment")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--seeds", type=int, default=500)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    roots = stationary_points()
    theta0 = float(roots[0])
    print("stationary points (local min, barrier, global min):", roots)
    print("initial theta =", theta0, "  L(init) =", loss(theta0))
    print("L(local)=%.4f  L(barrier)=%.4f  L(global)=%.4f"
          % (loss(roots[0]), loss(roots[1]), loss(roots[2])))

    rows = []
    summary = []
    traj_out = {"theta0": theta0, "stationary_points": roots}

    settings = [(B, B) for B in args.batch_sizes] + [(None, 0)]
    for B, label in settings:
        theta, escaped, traj = simulate(B, theta0, args.eta, args.steps,
                                        args.seeds, seed=12345 + label)
        name = "full" if B is None else str(B)
        traj_out[f"traj_{name}"] = traj
        for i in range(args.seeds):
            rows.append(dict(batch_size=name, seed=i,
                             initial_theta=theta0, final_theta=float(theta[i]),
                             final_loss=float(loss(theta[i])),
                             escaped=int(escaped[i])))
        prob = float(escaped.mean())
        lo, hi = wilson_ci(prob, args.seeds)
        summary.append(dict(batch_size=name, n_seeds=args.seeds,
                            escape_prob=prob, ci_low=lo, ci_high=hi,
                            mean_final_theta=float(theta.mean()),
                            mean_final_loss=float(loss(theta).mean())))
        print(f"B={name:>4}: escape_prob={prob:.3f}  CI=[{lo:.3f},{hi:.3f}]  "
              f"mean_theta={theta.mean():.2f}  mean_loss={loss(theta).mean():.3f}")

    raw_path = os.path.join(args.out_dir, "step6_toy_runs.csv")
    with open(raw_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    sum_path = os.path.join(args.out_dir, "step6_toy_summary.csv")
    with open(sum_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    np.savez_compressed(os.path.join(args.out_dir, "step6_toy_trajectories.npz"),
                        **traj_out)
    print(f"\nSaved: {raw_path}\nSaved: {sum_path}")


if __name__ == "__main__":
    main()
