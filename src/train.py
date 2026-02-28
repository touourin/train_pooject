import argparse
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_utils import BertDataset, TextCnnDataset, build_vocab, read_csv_data
from src.models.bert_classifier import BertClassifier
from src.models.textcnn import TextCNN


def parse_args():
    parser = argparse.ArgumentParser(description="中文文本分类训练")
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, default="")
    parser.add_argument("--val_ratio", type=float, default=0.1)

    parser.add_argument("--model", type=str, default="textcnn", choices=["textcnn", "bert"])
    parser.add_argument("--bert_model_name", type=str, default="bert-base-chinese")

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_filters", type=int, default=128)
    parser.add_argument("--kernel_sizes", type=str, default="3,4,5")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--vocab_min_freq", type=int, default=1)
    parser.add_argument("--vocab_max_size", type=int, default=50000)

    parser.add_argument("--scheduler", type=str, default="plateau", choices=["none", "plateau", "cosine"])
    parser.add_argument("--scheduler_factor", type=float, default=0.5)
    parser.add_argument("--scheduler_patience", type=int, default=1)
    parser.add_argument("--scheduler_min_lr", type=float, default=1e-6)

    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save_dir", type=str, default="outputs")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str):
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_label_mapping(samples: Sequence[Tuple[str, str]]) -> Dict[str, int]:
    labels = sorted({label for _, label in samples})
    return {label: idx for idx, label in enumerate(labels)}


def split_train_val_samples(
    samples: Sequence[Tuple[str, str]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("--val_ratio 必须在 (0, 1) 区间")
    if len(samples) < 2:
        raise ValueError("样本数量小于 2，无法自动划分训练/验证集")

    label_groups = defaultdict(list)
    for text, label in samples:
        label_groups[label].append((text, label))

    rng = random.Random(seed)
    train_samples: List[Tuple[str, str]] = []
    val_samples: List[Tuple[str, str]] = []

    for group in label_groups.values():
        rng.shuffle(group)
        if len(group) <= 1:
            train_samples.extend(group)
            continue

        n_val = int(round(len(group) * val_ratio))
        n_val = max(1, n_val)
        n_val = min(n_val, len(group) - 1)

        val_samples.extend(group[:n_val])
        train_samples.extend(group[n_val:])

    if not val_samples:
        shuffled = list(samples)
        rng.shuffle(shuffled)
        split_idx = int(round(len(shuffled) * val_ratio))
        split_idx = max(1, split_idx)
        split_idx = min(split_idx, len(shuffled) - 1)
        val_samples = shuffled[:split_idx]
        train_samples = shuffled[split_idx:]

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    if not train_samples or not val_samples:
        raise ValueError("自动划分失败：训练集或验证集为空，请检查样本规模")

    return train_samples, val_samples


def validate_label_coverage(train_samples: Sequence[Tuple[str, str]], val_samples: Sequence[Tuple[str, str]]):
    train_labels = {label for _, label in train_samples}
    val_labels = {label for _, label in val_samples}
    unknown_labels = sorted(val_labels - train_labels)
    if unknown_labels:
        raise ValueError(
            "验证集包含训练集中不存在的标签: " + ", ".join(unknown_labels)
        )


def compute_metrics(preds: List[int], labels: List[int], num_classes: int):
    total = len(labels)
    correct = sum(int(p == y) for p, y in zip(preds, labels))
    accuracy = correct / total if total > 0 else 0.0

    f1_scores = []
    for cls in range(num_classes):
        tp = sum(1 for p, y in zip(preds, labels) if p == cls and y == cls)
        fp = sum(1 for p, y in zip(preds, labels) if p == cls and y != cls)
        fn = sum(1 for p, y in zip(preds, labels) if p != cls and y == cls)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / num_classes if num_classes > 0 else 0.0
    return accuracy, macro_f1


def move_batch_to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def build_scheduler(args, optimizer):
    if args.scheduler == "none":
        return None
    if args.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            min_lr=args.scheduler_min_lr,
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.scheduler_min_lr,
    )


def step_scheduler(scheduler, scheduler_name: str, metric_value: float):
    if scheduler is None:
        return
    if scheduler_name == "plateau":
        scheduler.step(metric_value)
    else:
        scheduler.step()


def current_lr(optimizer):
    return optimizer.param_groups[0]["lr"]


def train_one_epoch(model, dataloader, optimizer, criterion, device, model_type: str):
    model.train()
    total_loss = 0.0

    for batch in tqdm(dataloader, desc="Train", leave=False):
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad()
        if model_type == "textcnn":
            logits = model(input_ids=batch["input_ids"])
        else:
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                token_type_ids=batch.get("token_type_ids"),
            )
        loss = criterion(logits, batch["labels"])
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, model_type: str, num_classes: int):
    model.eval()
    total_loss = 0.0
    preds = []
    labels = []

    for batch in tqdm(dataloader, desc="Eval", leave=False):
        batch = move_batch_to_device(batch, device)

        if model_type == "textcnn":
            logits = model(input_ids=batch["input_ids"])
        else:
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                token_type_ids=batch.get("token_type_ids"),
            )
        loss = criterion(logits, batch["labels"])
        total_loss += loss.item()

        pred = torch.argmax(logits, dim=-1)
        preds.extend(pred.detach().cpu().tolist())
        labels.extend(batch["labels"].detach().cpu().tolist())

    accuracy, macro_f1 = compute_metrics(preds, labels, num_classes)
    avg_loss = total_loss / max(len(dataloader), 1)
    return avg_loss, accuracy, macro_f1


def save_metadata(path: str, metadata: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    os.makedirs(args.save_dir, exist_ok=True)

    train_samples = read_csv_data(args.train_path)

    if args.val_path:
        val_samples = read_csv_data(args.val_path)
        split_info = f"manual val_path={args.val_path}"
    else:
        train_samples, val_samples = split_train_val_samples(
            samples=train_samples,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        split_info = f"auto split val_ratio={args.val_ratio}"

    validate_label_coverage(train_samples, val_samples)

    label2id = build_label_mapping(train_samples)
    id2label = {idx: label for label, idx in label2id.items()}
    num_classes = len(label2id)

    if args.model == "textcnn":
        train_texts = [text for text, _ in train_samples]
        vocab = build_vocab(
            texts=train_texts,
            min_freq=args.vocab_min_freq,
            max_size=args.vocab_max_size,
        )

        train_ds = TextCnnDataset(train_samples, vocab, label2id, args.max_len)
        val_ds = TextCnnDataset(val_samples, vocab, label2id, args.max_len)

        kernel_sizes = tuple(int(x) for x in args.kernel_sizes.split(","))
        model = TextCNN(
            vocab_size=len(vocab),
            embed_dim=args.embed_dim,
            num_classes=num_classes,
            num_filters=args.num_filters,
            kernel_sizes=kernel_sizes,
            dropout=args.dropout,
        )

        metadata = {
            "model_type": "textcnn",
            "label2id": label2id,
            "id2label": id2label,
            "vocab": vocab,
            "max_len": args.max_len,
            "embed_dim": args.embed_dim,
            "num_filters": args.num_filters,
            "kernel_sizes": list(kernel_sizes),
            "dropout": args.dropout,
        }
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.bert_model_name)
        train_ds = BertDataset(train_samples, tokenizer, label2id, args.max_len)
        val_ds = BertDataset(val_samples, tokenizer, label2id, args.max_len)
        model = BertClassifier(
            model_name=args.bert_model_name,
            num_classes=num_classes,
            dropout=args.dropout,
        )
        metadata = {
            "model_type": "bert",
            "label2id": label2id,
            "id2label": id2label,
            "bert_model_name": args.bert_model_name,
            "max_len": args.max_len,
            "dropout": args.dropout,
        }

    metadata["train_config"] = {
        "split_info": split_info,
        "scheduler": args.scheduler,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
    }

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = build_scheduler(args, optimizer)

    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Num classes: {num_classes}")
    print(f"Split: {split_info}")
    print(f"Scheduler: {args.scheduler}")
    print(f"Early stop patience: {args.early_stop_patience}")
    print(f"Train size: {len(train_ds)} | Val size: {len(val_ds)}")

    best_f1 = -1.0
    no_improve_epochs = 0

    best_ckpt_path = os.path.join(args.save_dir, "best_model.pt")
    metadata_path = os.path.join(args.save_dir, "metadata.json")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            model_type=args.model,
        )

        val_loss, val_acc, val_f1 = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            model_type=args.model,
            num_classes=num_classes,
        )

        step_scheduler(scheduler, args.scheduler, val_f1)
        lr_now = current_lr(optimizer)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f} | "
            f"lr={lr_now:.8f}"
        )

        if val_f1 > best_f1 + args.early_stop_min_delta:
            best_f1 = val_f1
            no_improve_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "metadata": metadata,
                },
                best_ckpt_path,
            )
            save_metadata(metadata_path, metadata)
            print(f"Saved best checkpoint to: {best_ckpt_path}")
        else:
            no_improve_epochs += 1

        if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
            print(
                "Early stopping triggered at epoch "
                f"{epoch}, best val macro F1={best_f1:.4f}"
            )
            break

    print(f"Training done. Best val macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
