"""Grid experiment: learning rate x batch size, 10 epochs, repeated seeds.

Uses helper functions from train.py.
Run: python exp_lr_batch_grid.py
Output: ./results/lr_batch_runs.csv and ./results/lr_batch_summary.csv
"""
import argparse
import csv
import itertools
import os
import statistics
import time
from collections import defaultdict
from types import SimpleNamespace

import torch
import torch.nn as nn
from train import set_seed, build_mlp, get_loaders, evaluate


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--learning-rates', nargs='+', type=float, default=[0.005, 0.01, 0.05, 0.1, 0.5, 1])
    p.add_argument('--batch-sizes', nargs='+', type=int, default=[8, 16, 32, 64, 128, 256, 512, 1024])
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--momentum', type=float, default=0.0)
    p.add_argument('--hidden', nargs='+', type=int, default=[256, 128])
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--out-dir', default='./results')
    p.add_argument('--workers', type=int, default=0)
    return p.parse_args()


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def main():
    a = args_parser()
    if a.epochs < 1 or a.runs < 1 or not a.learning_rates or not a.batch_sizes:
        raise ValueError('epochs and runs must be positive; parameter lists cannot be empty')
    if any(x <= 0 for x in a.learning_rates) or any(x < 1 for x in a.batch_sizes):
        raise ValueError('learning rates and batch sizes must be positive')
    if len(set(a.learning_rates)) != len(a.learning_rates) or len(set(a.batch_sizes)) != len(a.batch_sizes):
        raise ValueError('Learning rates and batch sizes must not contain duplicates')
    if not 0 <= a.momentum < 1 or any(x < 1 for x in a.hidden):
        raise ValueError('Invalid momentum or hidden sizes')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    raw_path = os.path.join(a.out_dir, 'lr_batch_runs.csv')
    summary_path = os.path.join(a.out_dir, 'lr_batch_summary.csv')
    fields = ['learning_rate', 'batch_size', 'seed', 'epoch', 'train_loss', 'train_acc',
              'test_loss', 'test_acc', 'train_time_sec', 'eval_time_sec', 'epoch_time_sec']
    observations = defaultdict(list)
    total = len(a.learning_rates) * len(a.batch_sizes) * a.runs
    count = 0
    print(f'Device: {device}; {total} training runs, {a.epochs} epochs each', flush=True)
    with open(raw_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in range(a.runs):
            for lr, batch_size in itertools.product(a.learning_rates, a.batch_sizes):
                seed = a.seed + run
                count += 1
                set_seed(seed)
                loader_args = SimpleNamespace(seed=seed, batch_size=batch_size,
                                              data_dir=a.data_dir, workers=a.workers)
                train_loader, test_loader = get_loaders(loader_args, device)
                model = build_mlp(a.hidden).to(device)
                criterion = nn.CrossEntropyLoss()
                optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=a.momentum)
                print(f'[{count}/{total}] lr={lr:g}, batch={batch_size}, seed={seed}', flush=True)
                for epoch in range(1, a.epochs + 1):
                    model.train()
                    sync(device)
                    start = time.perf_counter()
                    loss_sum = 0.0
                    correct = samples = 0
                    for x, y in train_loader:
                        x, y = x.to(device), y.to(device)
                        optimizer.zero_grad()
                        output = model(x.flatten(1))
                        loss = criterion(output, y)
                        loss.backward()
                        optimizer.step()
                        n = y.size(0)
                        loss_sum += loss.item() * n
                        correct += (output.argmax(1) == y).sum().item()
                        samples += n
                    sync(device)
                    train_seconds = time.perf_counter() - start
                    start_eval = time.perf_counter()
                    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
                    sync(device)
                    eval_seconds = time.perf_counter() - start_eval
                    row = dict(learning_rate=lr, batch_size=batch_size, seed=seed, epoch=epoch,
                               train_loss=loss_sum / samples, train_acc=correct / samples,
                               test_loss=test_loss, test_acc=test_acc,
                               train_time_sec=train_seconds, eval_time_sec=eval_seconds,
                               epoch_time_sec=train_seconds + eval_seconds)
                    writer.writerow(row)
                    f.flush()
                    observations[(lr, batch_size, epoch)].append(row)
                    print(f'  epoch {epoch:2d}: test={100*test_acc:.2f}%, '
                          f'train={train_seconds:.2f}s, eval={eval_seconds:.2f}s', flush=True)
    summary_fields = ['learning_rate', 'batch_size', 'epoch', 'runs',
                      'mean_test_acc', 'std_test_acc', 'mean_test_acc_percent',
                      'std_test_acc_percent', 'mean_train_time_sec', 'std_train_time_sec',
                      'mean_eval_time_sec', 'mean_epoch_time_sec']
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for lr, b in itertools.product(a.learning_rates, a.batch_sizes):
            for epoch in range(1, a.epochs + 1):
                rows = observations[(lr, b, epoch)]
                def avg(key):
                    return statistics.mean(row[key] for row in rows)
                def sd(key):
                    return statistics.stdev(row[key] for row in rows) if len(rows) > 1 else 0.0
                writer.writerow(dict(learning_rate=lr, batch_size=b, epoch=epoch,
                                     runs=len(rows), mean_test_acc=avg('test_acc'),
                                     std_test_acc=sd('test_acc'),
                                     mean_test_acc_percent=100 * avg('test_acc'),
                                     std_test_acc_percent=100 * sd('test_acc'),
                                     mean_train_time_sec=avg('train_time_sec'),
                                     std_train_time_sec=sd('train_time_sec'),
                                     mean_eval_time_sec=avg('eval_time_sec'),
                                     mean_epoch_time_sec=avg('epoch_time_sec')))
    print(f'Saved: {raw_path}\nSaved: {summary_path}')


if __name__ == '__main__':
    main()
