import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.course_io import write_json, write_jsonl
from _shared.torch_runtime import device_arg, select_device

from .crnn import CRNN, greedy_decode


def edit_distance(a, b):
    """Levenshtein 距离，保留动态规划的前一行。"""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def run_epoch(model, batches, device, optimizer=None, decoder=greedy_decode):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=False)
    loss_sum, samples = 0.0, 0
    rows = []
    with torch.set_grad_enabled(training):
        for images, lengths, targets, target_lengths, texts, names in batches:
            if training:
                optimizer.zero_grad()
            log_probs = model(images.to(device), lengths).log_softmax(dim=2)
            loss = loss_fn(log_probs, targets.to(device), lengths, target_lengths)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError("CTC loss 非有限，请检查学习率、时间步和重复字符。")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
                optimizer.step()
            else:
                predictions = decoder(log_probs.cpu(), lengths)
                rows.extend({"image": name, "reference": text, "prediction": pred,
                             "edits": edit_distance(text, pred)}
                            for name, text, pred in zip(names, texts, predictions))
            loss_sum += loss_value * len(texts)
            samples += len(texts)
    metrics = {"samples": samples, "loss": loss_sum / samples}
    if not training:
        metrics["exact_accuracy"] = sum(row["edits"] == 0 for row in rows) / samples
        metrics["cer"] = sum(row["edits"] for row in rows) / sum(len(row["reference"]) for row in rows)
    return metrics, rows


def load_checkpoint(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    model = CRNN(config["hidden"], config["layers"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device), config


def save_report(out, metrics, rows):
    write_json(out / "metrics.json", metrics)
    write_jsonl(out / "predictions.jsonl", rows)
