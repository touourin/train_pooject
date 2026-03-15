import argparse
import csv
import glob
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from statistics import mean, pstdev
from typing import Dict, List, Sequence, Tuple

from src.data_utils import read_csv_data


def parse_args():
    parser = argparse.ArgumentParser(description="TextCNN 5-fold 交叉验证训练")
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42, help="fold 划分随机种子")
    parser.add_argument("--run_name", type=str, default="textcnn_cv")
    parser.add_argument("--save_dir", type=str, default="outputs")

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_len", type=int, default=96)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_filters", type=int, default=128)
    parser.add_argument("--kernel_sizes", type=str, default="3,4,5")
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--vocab_min_freq", type=int, default=1)
    parser.add_argument("--vocab_max_size", type=int, default=50000)

    parser.add_argument("--scheduler", type=str, default="plateau", choices=["none", "plateau", "cosine"])
    parser.add_argument("--scheduler_factor", type=float, default=0.5)
    parser.add_argument("--scheduler_patience", type=int, default=2)
    parser.add_argument("--scheduler_min_lr", type=float, default=1e-6)
    parser.add_argument("--early_stop_patience", type=int, default=5)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def build_run_id(run_name: str):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = run_name.strip().replace(" ", "_")
    return f"{safe_name}_{timestamp}" if safe_name else timestamp


def stratified_kfold_indices(
    samples: Sequence[Tuple[str, str]],
    n_splits: int,
    seed: int,
) -> List[List[int]]:
    if n_splits < 2:
        raise ValueError("--n_splits 必须 >= 2")
    if len(samples) < n_splits:
        raise ValueError("样本数小于 n_splits，无法进行 K 折")

    label_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, (_, label) in enumerate(samples):
        label_to_indices[label].append(idx)

    label_counts = {label: len(idxs) for label, idxs in label_to_indices.items()}
    min_label_count = min(label_counts.values())
    if min_label_count < 2:
        rare_labels = sorted([k for k, v in label_counts.items() if v < 2])
        raise ValueError(
            "以下标签样本数 < 2，无法保证每折训练集包含全部标签: " + ", ".join(rare_labels)
        )

    rng = random.Random(seed)
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    for indices in label_to_indices.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        for pos, idx in enumerate(shuffled):
            folds[pos % n_splits].append(idx)

    for fold in folds:
        rng.shuffle(fold)

    empty_folds = [i + 1 for i, fold in enumerate(folds) if not fold]
    if empty_folds:
        raise ValueError(f"以下 fold 为空: {empty_folds}，请减小 n_splits")

    return folds


def write_samples_csv(path: str, samples: Sequence[Tuple[str, str]]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        for text, label in samples:
            writer.writerow({"text": text, "label": label})


def run_one_fold(args, fold_idx: int, cv_run_id: str, train_csv: str, val_csv: str, fold_seed: int):
    fold_name = f"{cv_run_id}_fold{fold_idx}"
    fold_save_dir = os.path.join(args.save_dir, "cv_models", cv_run_id, f"fold{fold_idx}")
    os.makedirs(fold_save_dir, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "src.train",
        "--train_path",
        train_csv,
        "--val_path",
        val_csv,
        "--model",
        "textcnn",
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--weight_decay",
        str(args.weight_decay),
        "--max_len",
        str(args.max_len),
        "--seed",
        str(fold_seed),
        "--embed_dim",
        str(args.embed_dim),
        "--num_filters",
        str(args.num_filters),
        "--kernel_sizes",
        args.kernel_sizes,
        "--dropout",
        str(args.dropout),
        "--vocab_min_freq",
        str(args.vocab_min_freq),
        "--vocab_max_size",
        str(args.vocab_max_size),
        "--scheduler",
        args.scheduler,
        "--scheduler_factor",
        str(args.scheduler_factor),
        "--scheduler_patience",
        str(args.scheduler_patience),
        "--scheduler_min_lr",
        str(args.scheduler_min_lr),
        "--early_stop_patience",
        str(args.early_stop_patience),
        "--early_stop_min_delta",
        str(args.early_stop_min_delta),
        "--device",
        args.device,
        "--save_dir",
        fold_save_dir,
        "--run_name",
        fold_name,
    ]

    print(f"[Fold {fold_idx}] train={train_csv} | val={val_csv} | seed={fold_seed}")
    subprocess.run(cmd, check=True)

    log_dir = os.path.join(fold_save_dir, "logs")
    pattern = os.path.join(log_dir, f"{fold_name}_*.json")
    matched = sorted(glob.glob(pattern))
    if not matched:
        raise RuntimeError(f"[Fold {fold_idx}] 未找到 run log: {pattern}")

    run_log_path = matched[-1]
    with open(run_log_path, "r", encoding="utf-8") as f:
        run_log = json.load(f)

    fold_metrics = {
        "fold": fold_idx,
        "seed": fold_seed,
        "run_id": run_log.get("run_id", ""),
        "best_val_macro_f1": run_log.get("best_val_macro_f1", 0.0),
        "best_val_acc": run_log.get("best_val_acc", 0.0),
        "best_epoch": run_log.get("best_epoch", 0),
        "epochs_ran": run_log.get("epochs_ran", 0),
        "run_log": run_log_path,
    }
    print(
        f"[Fold {fold_idx}] "
        f"best_f1={fold_metrics['best_val_macro_f1']:.6f} | "
        f"best_acc={fold_metrics['best_val_acc']:.6f}"
    )
    return fold_metrics


def aggregate_metrics(fold_metrics: Sequence[dict]):
    f1_list = [float(x["best_val_macro_f1"]) for x in fold_metrics]
    acc_list = [float(x["best_val_acc"]) for x in fold_metrics]
    return {
        "f1_mean": mean(f1_list),
        "f1_std": pstdev(f1_list) if len(f1_list) > 1 else 0.0,
        "f1_min": min(f1_list),
        "f1_max": max(f1_list),
        "acc_mean": mean(acc_list),
        "acc_std": pstdev(acc_list) if len(acc_list) > 1 else 0.0,
        "acc_min": min(acc_list),
        "acc_max": max(acc_list),
    }


def main():
    args = parse_args()
    samples = read_csv_data(args.train_path)
    label_counts = Counter(label for _, label in samples)

    cv_run_id = build_run_id(args.run_name)
    split_dir = os.path.join(args.save_dir, "cv_splits", cv_run_id)
    report_dir = os.path.join(args.save_dir, "cv_reports")
    os.makedirs(split_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    print(f"CV run id: {cv_run_id}")
    print(f"Samples: {len(samples)} | Labels: {dict(label_counts)}")

    folds = stratified_kfold_indices(samples=samples, n_splits=args.n_splits, seed=args.seed)
    all_indices = set(range(len(samples)))

    fold_reports = []
    for i, val_indices in enumerate(folds, start=1):
        val_set = set(val_indices)
        train_indices = sorted(all_indices - val_set)
        train_samples = [samples[idx] for idx in train_indices]
        val_samples = [samples[idx] for idx in val_indices]

        train_csv = os.path.join(split_dir, f"fold{i}_train.csv")
        val_csv = os.path.join(split_dir, f"fold{i}_val.csv")
        write_samples_csv(train_csv, train_samples)
        write_samples_csv(val_csv, val_samples)

        fold_seed = args.seed + i
        fold_report = run_one_fold(
            args=args,
            fold_idx=i,
            cv_run_id=cv_run_id,
            train_csv=train_csv,
            val_csv=val_csv,
            fold_seed=fold_seed,
        )
        fold_reports.append(fold_report)

    overall = aggregate_metrics(fold_reports)
    summary = {
        "cv_run_id": cv_run_id,
        "n_splits": args.n_splits,
        "dataset": {
            "train_path": args.train_path,
            "num_samples": len(samples),
            "label_counts": dict(label_counts),
        },
        "train_args": vars(args),
        "fold_metrics": fold_reports,
        "overall": overall,
    }

    summary_path = os.path.join(report_dir, f"{cv_run_id}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("==== 5-Fold Summary ====")
    print(f"f1_mean={overall['f1_mean']:.6f} | f1_std={overall['f1_std']:.6f} | "
          f"f1_min={overall['f1_min']:.6f} | f1_max={overall['f1_max']:.6f}")
    print(f"acc_mean={overall['acc_mean']:.6f} | acc_std={overall['acc_std']:.6f} | "
          f"acc_min={overall['acc_min']:.6f} | acc_max={overall['acc_max']:.6f}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
