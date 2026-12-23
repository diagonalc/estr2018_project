"""Reusable MNIST MLP + SGD training utilities, plus a standalone baseline CLI.

Run: python train.py --seed 0 --batch-size 64 --lr 0.1 --epochs 5
Other experiments can import run_training, get_loaders, build_mlp, etc.
"""
import argparse
import csv
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested='auto'):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return torch.device(requested)


def build_mlp(hidden=(256, 128), in_dim=784, num_classes=10):
    layers = []
    prev = in_dim
    for h in hidden:
        layers.extend([nn.Linear(prev, h), nn.ReLU()])
        prev = h
    layers.append(nn.Linear(prev, num_classes))
    return nn.Sequential(*layers)


def mnist_datasets(data_dir='data'):
    tfm = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))
    ])
    return (datasets.MNIST(data_dir, train=True, download=True, transform=tfm),
            datasets.MNIST(data_dir, train=False, download=True, transform=tfm))


def get_loaders(args, device, datasets_pair=None):
    train_ds, test_ds = datasets_pair if datasets_pair is not None else mnist_datasets(args.data_dir)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=args.workers,
                              pin_memory=device.type == 'cuda')
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == 'cuda')
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x.flatten(1))
        loss_sum += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    t0 = time.time()
    loss_sum = 0.0
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x.flatten(1))
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total, time.time() - t0


def run_training(*, seed=0, batch_size=64, lr=0.1, momentum=0.0, epochs=5,
                 hidden=(256, 128), device='auto', data_dir='data', workers=0,
                 datasets_pair=None, on_epoch=None):
    """Train a fresh model and return per-epoch dictionaries; accuracies are fractions.

    on_epoch(row) is called after each epoch, useful for incremental CSV saving.
    Datasets can be preloaded and shared across independent runs.
    """
    if epochs < 1 or batch_size < 1 or lr <= 0 or not (0 <= momentum < 1):
        raise ValueError('Require epochs>=1, batch_size>=1, lr>0, 0<=momentum<1')
    set_seed(seed)
    dev = resolve_device(device)
    args = SimpleNamespace(seed=seed, batch_size=batch_size, data_dir=data_dir, workers=workers)
    train_loader, test_loader = get_loaders(args, dev, datasets_pair)
    model = build_mlp(hidden).to(dev)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    rows = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc, elapsed = train_one_epoch(model, train_loader, optimizer,
                                                         criterion, dev)
        test_loss, test_acc = evaluate(model, test_loader, criterion, dev)
        row = dict(seed=seed, batch_size=batch_size, lr=lr, momentum=momentum,
                   epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   test_loss=test_loss, test_acc=test_acc, epoch_time_sec=elapsed)
        rows.append(row)
        if on_epoch is not None:
            on_epoch(row)
    return rows


def parse_args():
    p = argparse.ArgumentParser(description='MLP + SGD on MNIST')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--momentum', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--hidden', type=int, nargs='+', default=[256, 128])
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--out-dir', default='results')
    p.add_argument('--workers', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    def log(row):
        print(f"epoch {row['epoch']:2d}/{args.epochs} | "
              f"train_loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
              f"test_loss {row['test_loss']:.4f} acc {row['test_acc']:.4f} | "
              f"{row['epoch_time_sec']:.2f}s", flush=True)
    rows = run_training(seed=args.seed, batch_size=args.batch_size, lr=args.lr,
                        momentum=args.momentum, epochs=args.epochs, hidden=args.hidden,
                        device=args.device, data_dir=args.data_dir, workers=args.workers,
                        on_epoch=log)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir,
                        f'step1_seed{args.seed}_bs{args.batch_size}_lr{args.lr}.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"final test acc: {rows[-1]['test_acc']:.4f}\nsaved: {path}")


if __name__ == '__main__':
    main()
