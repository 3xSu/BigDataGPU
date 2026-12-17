from collections import Counter
import json
import unicodedata

import torch
from torch.utils.data import DataLoader

PAD = 0
UNK = 1


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def load_rows(root, split, labels):
    with (root / f"{split}.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or any(not row["text"] or row["label"] not in labels for row in rows):
        raise ValueError(f"空样本或未知类别：{split}")
    return rows


def vocab_from_train(rows, min_freq=1):
    counts = Counter(char for row in rows for char in row["text"])
    ordered = sorted(counts, key=lambda char: (-counts[char], char))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for char in ordered:
        if counts[char] >= min_freq:
            vocab[char] = len(vocab)
    return vocab


def encode_texts(texts, config, tokenizer=None):
    max_len = config["max_len"]
    if tokenizer is not None:
        return dict(tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"))
    vocab = config["vocab"]
    ids = [[vocab.get(char, UNK) for char in text[:max_len]] or [UNK] for text in texts]
    lengths = torch.tensor([len(row) for row in ids])
    # 至少 4 个位置，适配 TextCNN 中宽度为 4 的卷积核。
    width = max(4, max(map(len, ids)))
    tokens = torch.tensor([row + [PAD] * (width - len(row)) for row in ids])
    return {"input_ids": tokens, "lengths": lengths}


def make_loader(rows, config, tokenizer, batch_size, *, shuffle=False, seed=42):
    label_ids = {label: index for index, label in enumerate(config["labels"])}

    def collate(batch):
        inputs = encode_texts([row["text"] for row in batch], config, tokenizer)
        targets = torch.tensor([label_ids[row["label"]] for row in batch])
        return inputs, targets, batch

    return DataLoader(
        rows, batch_size=batch_size, collate_fn=collate, num_workers=0,
        shuffle=shuffle, generator=torch.Generator().manual_seed(seed),
    )
