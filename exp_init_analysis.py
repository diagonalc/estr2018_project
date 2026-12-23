"""Step 5: random weight initialization experiment.

Compares initialization schemes under a fixed training setup:
  default       PyTorch default Linear init (fan-in scaled uniform) -- no-op
  xavier        xavier_normal_  (variance ~ 2/(fan_in+fan_out))
  he            kaiming_normal_ with ReLU (variance ~ 2/fan_in)
  normal_small  Normal(0, 0.01^2), fixed std, NOT fan-in scaled (control)
  normal_large  Normal(0, 1.0^2), fixed std, NOT fan-in scaled (control)

Bias terms are left at the PyTorch default for every scheme; only weights change.
Training setup is fixed: MNIST, MLP 784-256-128, SGD, lr=0.05, batch=64, 5 epochs.

Output:
  <out-dir>/init_runs.csv     per-scheme/seed/epoch rows
  <out-dir>/init_summary.csv  mean/std per scheme/epoch
"""
import argparse
import csv
import math
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.init as init
from train import (build_mlp, evaluate, get_loaders, mnist_datasets,
                   set_seed, train_one_epoch)


def parse_args():
    p = argparse.ArgumentParser(description="Step 5: initialization schemes")
    p.add_argument("--schemes", nargs="+",
                   default=["default", "xavier", "he", "normal_small", "normal_large"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--workers", type=int, default=0)
    return p.parse_args()


def apply_init(model, scheme):
    for m in model.modules():
        if not isinstance(m, nn.Linear):
            continue
        if scheme == "default":
            continue
        elif scheme == "xavier":
            init.xavier_normal_(m.weight)
        elif scheme == "he":
            init.kaiming_normal_(m.weight, nonlinearity="relu")
        elif scheme == "normal_small":
            init.normal_(m.weight, 0.0, 0.01)
        elif scheme == "normal_large":
            init.normal_(m.weight, 0.0, 1.0)
        else:
            raise ValueError(f"unknown scheme: {scheme}")


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device={device}  schemes={args.schemes}  seeds={args.seeds}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    datasets_pair = mnist_datasets(args.data_dir)
    fields = ["scheme", "seed", "epoch", "train_loss", "train_acc",
              "test_loss", "test_acc", "epoch_time_sec", "diverged"]
    rows = []

    for scheme in args.schemes:
        for seed in args.seeds:
            set_seed(seed)
            loader_args = SimpleNamespace(seed=seed, batch_size=args.batch_size,
                                          data_dir=args.data_dir, workers=args.workers)
            train_loader, test_loader = get_loaders(loader_args, device, datasets_pair)
            model = build_mlp(args.hidden).to(device)
            apply_init(model, scheme)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                        momentum=args.momentum)
            print(f"\n[{scheme}] seed {seed}", flush=True)
            for epoch in range(1, args.epochs + 1):
                train_loss, train_acc, elapsed = train_one_epoch(
                    model, train_loader, optimizer, criterion, device)
                test_loss, test_acc = evaluate(model, test_loader, criterion, device)
                diverged = not (math.isfinite(train_loss) and math.isfinite(test_loss))
                row = dict(scheme=scheme, seed=seed, epoch=epoch,
                           train_loss=train_loss, train_acc=train_acc,
                           test_loss=test_loss, test_acc=test_acc,
                           epoch_time_sec=elapsed, diverged=diverged)
                rows.append(row)
                print(f"  epoch {epoch}: train_acc {100*train_acc:.2f}%  "
                      f"test_acc {100*test_acc:.2f}%  "
                      f"test_loss {test_loss:.4f}  diverged={diverged}", flush=True)

    raw_path = os.path.join(args.out_dir, "init_runs.csv")
    with open(raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # summary
    summary_path = os.path.join(args.out_dir, "init_summary.csv")
    by_key = {}
    for r in rows:
        by_key.setdefault((r["scheme"], r["epoch"]), []).append(r)
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "scheme", "epoch", "runs", "mean_test_acc", "std_test_acc",
            "mean_test_acc_percent", "std_test_acc_percent",
            "mean_test_loss", "std_test_loss"])
        writer.writeheader()
        for scheme in args.schemes:
            for epoch in range(1, args.epochs + 1):
                rs = by_key[(scheme, epoch)]
                accs = [r["test_acc"] for r in rs]
                losses = [r["test_loss"] for r in rs]
                mean = sum(accs) / len(accs)
                var = sum((a - mean) ** 2 for a in accs) / (len(accs) - 1) if len(accs) > 1 else 0.0
                lmean = sum(losses) / len(losses)
                lvar = sum((x - lmean) ** 2 for x in losses) / (len(losses) - 1) if len(losses) > 1 else 0.0
                writer.writerow(dict(scheme=scheme, epoch=epoch, runs=len(rs),
                                     mean_test_acc=mean, std_test_acc=math.sqrt(var),
                                     mean_test_acc_percent=100 * mean,
                                     std_test_acc_percent=100 * math.sqrt(var),
                                     mean_test_loss=lmean, std_test_loss=math.sqrt(lvar)))
    print(f"\nSaved: {raw_path}\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
