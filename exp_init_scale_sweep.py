"""Step 5 (extended): initialization scale sweep on a deeper MLP.

Weight std = scale * sqrt(2 / fan_in), normal distribution.
scale = 1 corresponds to He initialization for ReLU.
Larger/smaller scale shows how the initialisation scale affects training.

Default network: 6 hidden layers x 128 ReLU units (784 -> 128x6 -> 10).
Default setup: 3 seeds, 5 epochs, SGD lr=0.05, batch=64, MNIST.

Output:
  <out-dir>/init_scale_runs.csv     per scale/seed/epoch rows
  <out-dir>/init_scale_summary.csv  mean/std per scale/epoch
"""
import argparse
import csv
import math
import os
import time
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.init as init
from torchvision import datasets
from train import (build_mlp, evaluate, get_loaders, mnist_datasets,
                   set_seed, train_one_epoch)


def parse_args():
    p = argparse.ArgumentParser(description="Step 5: initialization scale sweep")
    p.add_argument("--scales", type=float, nargs="+",
                   default=[0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--hidden", type=int, nargs="+",
                   default=[128, 128, 128, 128, 128, 128])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--data-loader", choices=["auto", "gpu_preload", "torch"],
                   default="auto",
                   help="gpu_preload: keep normalized MNIST tensors on GPU (faster)")
    p.add_argument("--stop-on-nan", action="store_true", default=True)
    return p.parse_args()


def load_mnist_tensors(data_dir, device):
    train_ds = datasets.MNIST(data_dir, train=True, download=True)
    test_ds = datasets.MNIST(data_dir, train=False, download=True)

    def prep(ds):
        x = ds.data.to(torch.float32).div(255.0)
        x = (x - 0.1307) / 0.3081
        x = x.view(x.size(0), -1).to(device)
        y = ds.targets.to(torch.long).to(device)
        return x, y

    return prep(train_ds), prep(test_ds)


def fast_train_epoch(model, x, y, optimizer, criterion, perm, batch_size):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for i in range(0, x.size(0), batch_size):
        idx = perm[i:i + batch_size]
        xb, yb = x[idx], y[idx]
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        nb = yb.size(0)
        loss_sum += loss.item() * nb
        correct += (out.argmax(dim=1) == yb).sum().item()
        total += nb
    return loss_sum / total, correct / total


@torch.no_grad()
def fast_evaluate(model, x, y, criterion, chunk=2000):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for i in range(0, x.size(0), chunk):
        xb, yb = x[i:i + chunk], y[i:i + chunk]
        out = model(xb)
        loss_sum += criterion(out, yb).item() * yb.size(0)
        correct += (out.argmax(dim=1) == yb).sum().item()
        total += yb.size(0)
    return loss_sum / total, correct / total


def apply_scale_init(model, scale):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            std = scale * math.sqrt(2.0 / m.in_features)
            init.normal_(m.weight, 0.0, std)
    # bias terms keep PyTorch default (same for every scale)


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device={device}  scales={args.scales}  seeds={args.seeds}  hidden={args.hidden}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    use_preload = (args.data_loader == "gpu_preload" or
                   (args.data_loader == "auto" and device.type == "cuda"))
    if use_preload:
        (x_train, y_train), (x_test, y_test) = load_mnist_tensors(args.data_dir, device)
        print(f"fast path: preloaded {x_train.size(0)} train / {x_test.size(0)} test "
              f"tensors on {device}", flush=True)
    else:
        datasets_pair = mnist_datasets(args.data_dir)
    fields = ["scale", "seed", "epoch", "train_loss", "train_acc",
              "test_loss", "test_acc", "epoch_time_sec", "diverged"]
    raw_path = os.path.join(args.out_dir, "init_scale_runs.csv")
    rows = []

    with open(raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for scale in args.scales:
            for seed in args.seeds:
                set_seed(seed)
                if not use_preload:
                    loader_args = SimpleNamespace(seed=seed, batch_size=args.batch_size,
                                                  data_dir=args.data_dir, workers=args.workers)
                    train_loader, test_loader = get_loaders(loader_args, device, datasets_pair)
                model = build_mlp(args.hidden).to(device)
                apply_scale_init(model, scale)
                criterion = nn.CrossEntropyLoss()
                optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                            momentum=args.momentum)
                shuffle_gen = torch.Generator().manual_seed(seed) if use_preload else None
                print(f"\n[scale s={scale:g}] seed {seed}", flush=True)
                for epoch in range(1, args.epochs + 1):
                    if use_preload:
                        perm = torch.randperm(x_train.size(0), generator=shuffle_gen).to(device)
                        t0 = time.perf_counter()
                        train_loss, train_acc = fast_train_epoch(
                            model, x_train, y_train, optimizer, criterion, perm, args.batch_size)
                        elapsed = time.perf_counter() - t0
                        test_loss, test_acc = fast_evaluate(model, x_test, y_test, criterion)
                    else:
                        train_loss, train_acc, elapsed = train_one_epoch(
                            model, train_loader, optimizer, criterion, device)
                        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
                    diverged = not (math.isfinite(train_loss) and math.isfinite(test_loss))
                    row = dict(scale=scale, seed=seed, epoch=epoch,
                               train_loss=train_loss, train_acc=train_acc,
                               test_loss=test_loss, test_acc=test_acc,
                               epoch_time_sec=elapsed, diverged=diverged)
                    rows.append(row)
                    writer.writerow(row)
                    f.flush()
                    print(f"  epoch {epoch}: train_acc {100*train_acc:.2f}%  "
                          f"test_acc {100*test_acc:.2f}%  "
                          f"test_loss {test_loss:.4f}  diverged={diverged}", flush=True)
                    if diverged and args.stop_on_nan:
                        print("  stopped early (NaN loss)", flush=True)
                        break

    summary_path = os.path.join(args.out_dir, "init_scale_summary.csv")
    by_key = {}
    for r in rows:
        by_key.setdefault((r["scale"], r["epoch"]), []).append(r)
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "scale", "epoch", "runs", "mean_test_acc", "std_test_acc",
            "mean_test_acc_percent", "std_test_acc_percent",
            "mean_test_loss", "std_test_loss"])
        writer.writeheader()
        for scale in args.scales:
            for epoch in range(1, args.epochs + 1):
                rs = by_key.get((scale, epoch), [])
                if not rs:
                    continue
                accs = [r["test_acc"] for r in rs]
                losses = [r["test_loss"] for r in rs]
                mean = sum(accs) / len(accs)
                var = sum((a - mean) ** 2 for a in accs) / (len(accs) - 1) if len(accs) > 1 else 0.0
                lmean = sum(losses) / len(losses)
                lvar = sum((x - lmean) ** 2 for x in losses) / (len(losses) - 1) if len(losses) > 1 else 0.0
                writer.writerow(dict(scale=scale, epoch=epoch, runs=len(rs),
                                     mean_test_acc=mean, std_test_acc=math.sqrt(var),
                                     mean_test_acc_percent=100 * mean,
                                     std_test_acc_percent=100 * math.sqrt(var),
                                     mean_test_loss=lmean, std_test_loss=math.sqrt(lvar)))
    print(f"\nSaved: {raw_path}\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
