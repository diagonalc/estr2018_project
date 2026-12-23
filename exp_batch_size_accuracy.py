"""Repeated batch-size experiment using shared training utilities in train.py.

Example: python exp_batch_size_accuracy.py --epochs 5 --runs 5
Output: ./results/batch_accuracy_runs.csv and ./results/batch_accuracy_summary.csv
"""
import argparse
import csv
import os
import statistics
from collections import defaultdict

from train import mnist_datasets, run_training


def parse_args():
    p = argparse.ArgumentParser(description='Batch size vs MNIST test accuracy')
    p.add_argument('--batch-sizes', nargs='+', type=int,
                   default=[16, 32, 64, 128, 256])
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--seed', type=int, default=0, help='Starting seed; seeds are seed, seed+1, ...')
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--momentum', type=float, default=0.0)
    p.add_argument('--hidden', type=int, nargs='+', default=[256, 128])
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--out-dir', default='./results')
    p.add_argument('--workers', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    if args.runs < 1 or args.epochs < 1 or any(b < 1 for b in args.batch_sizes):
        raise ValueError('Runs, epochs, and batch sizes must be positive')
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise ValueError('Batch sizes must be distinct')
    os.makedirs(args.out_dir, exist_ok=True)
    raw_path = os.path.join(args.out_dir, 'batch_accuracy_runs.csv')
    summary_path = os.path.join(args.out_dir, 'batch_accuracy_summary.csv')
    data = mnist_datasets(args.data_dir)  # download once; reuse in every run
    values = defaultdict(list)
    with open(raw_path, 'w', newline='') as f:
        fields = ['batch_size', 'seed', 'epoch', 'train_loss', 'train_acc',
                  'test_loss', 'test_acc', 'epoch_time_sec']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in range(args.runs):
            for batch_size in args.batch_sizes:
                seed = args.seed + run
                print(f'\nBatch size {batch_size}, run {run+1}/{args.runs}, seed {seed}', flush=True)
                def record(row):
                    writer.writerow({k: row[k] for k in fields})
                    f.flush()  # preserve completed epochs if interrupted
                    values[(batch_size, row['epoch'])].append(row['test_acc'])
                    print(f"  epoch {row['epoch']:2d}: test accuracy {100*row['test_acc']:.2f}%",
                          flush=True)
                run_training(seed=seed, batch_size=batch_size, lr=args.lr,
                             momentum=args.momentum, epochs=args.epochs,
                             hidden=args.hidden, device=args.device,
                             data_dir=args.data_dir, workers=args.workers,
                             datasets_pair=data, on_epoch=record)
    with open(summary_path, 'w', newline='') as f:
        fields = ['batch_size', 'epoch', 'runs', 'mean_test_acc', 'std_test_acc',
                  'mean_test_acc_percent', 'std_test_acc_percent']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for batch_size in args.batch_sizes:
            for epoch in range(1, args.epochs + 1):
                accuracies = values[(batch_size, epoch)]
                mean = statistics.mean(accuracies)
                sd = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
                writer.writerow(dict(batch_size=batch_size, epoch=epoch,
                                     runs=len(accuracies), mean_test_acc=mean,
                                     std_test_acc=sd, mean_test_acc_percent=100*mean,
                                     std_test_acc_percent=100*sd))
                if epoch == args.epochs:
                    print(f'B={batch_size}: final {100*mean:.3f}% +/- {100*sd:.3f}%')
    print(f'\nSaved: {raw_path}\nSaved: {summary_path}')


if __name__ == '__main__':
    main()
