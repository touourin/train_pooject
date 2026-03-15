import csv
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def read_csv_data(path: str) -> List[Tuple[str, str]]:
    samples: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "text" not in (reader.fieldnames or []) or "label" not in (reader.fieldnames or []):
            raise ValueError(f"{path} 必须包含 text,label 两列")
        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip()
            if text and label:
                samples.append((text, label))
    if not samples:
        raise ValueError(f"{path} 未读取到有效样本")
    return samples


def tokenize_zh_char(text: str) -> List[str]:
    return list(text.strip())


def build_vocab(
    texts: Sequence[str],
    min_freq: int = 1,
    max_size: int = 50000,
) -> Dict[str, int]:
    counter = Counter()
    for text in texts:
        counter.update(tokenize_zh_char(text))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    sorted_tokens = sorted(counter.items(), key=lambda x: (-x[1], x[0]))

    for token, freq in sorted_tokens:
        if freq < min_freq:
            continue
        if len(vocab) >= max_size:
            break
        vocab[token] = len(vocab)
    return vocab


def encode_text(text: str, vocab: Dict[str, int], max_len: int) -> List[int]:
    tokens = tokenize_zh_char(text)
    token_ids = [vocab.get(t, vocab[UNK_TOKEN]) for t in tokens][:max_len]
    if len(token_ids) < max_len:
        token_ids += [vocab[PAD_TOKEN]] * (max_len - len(token_ids))
    return token_ids


class TextCnnDataset(Dataset):
    def __init__(self, samples, vocab: Dict[str, int], label2id: Dict[str, int], max_len: int):
        self.samples = samples
        self.vocab = vocab
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)
  
    def __getitem__(self, idx):
        text, label = self.samples[idx]
        input_ids = encode_text(text, self.vocab, self.max_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(self.label2id[label], dtype=torch.long),
        }


class BertDataset(Dataset):
    def __init__(self, samples, tokenizer, label2id: Dict[str, int], max_len: int):
        self.samples = samples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoded.items()}
        item["labels"] = torch.tensor(self.label2id[label], dtype=torch.long)
        return item
