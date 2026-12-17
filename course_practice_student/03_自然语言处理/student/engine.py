import json
import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.course_io import write_json, write_jsonl
from _shared.torch_runtime import device_arg, select_device

from .models import build_baseline, logits_from_batch, open_bert


def classification_report(rows, labels):
    label_ids = {label: index for index, label in enumerate(labels)}
    size = len(labels)
    matrix = [[0] * size for _ in labels]
    for row in rows:
        matrix[label_ids[row["reference"]]][label_ids[row["prediction"]]] += 1
    per_class = {}
    for index, label in enumerate(labels):
        hit = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        per_class[label] = {
            "support": support,
            "precision": hit / predicted if predicted else 0.0,
            "recall": hit / support if support else 0.0,
            "f1": 2 * hit / (predicted + support) if predicted + support else 0.0,
        }
    result = {
        "samples": len(rows),
        "accuracy": sum(matrix[index][index] for index in range(size)) / len(rows),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / size,
        "per_class": per_class,
    }
    return result, matrix


def run_epoch(model, batches, device, labels, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss, samples = 0.0, 0
    predictions = []
    with torch.set_grad_enabled(training):
        for inputs, targets, rows in batches:
            if training:
                optimizer.zero_grad()
            logits = logits_from_batch(model, inputs, device)
            loss = criterion(logits, targets.to(device))
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("交叉熵为非有限值，请检查学习率和输入。")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            else:
                scores, indices = logits.softmax(dim=1).max(dim=1)
                predictions.extend({
                    "id": row["id"], "text": row["text"], "reference": row["label"],
                    "prediction": labels[index], "confidence": score,
                } for row, score, index in zip(rows, scores.cpu().tolist(), indices.cpu().tolist()))
            total_loss += value * len(rows)
            samples += len(rows)
    return total_loss / samples, predictions


def save_checkpoint(folder, config, model, tokenizer):
    folder.mkdir(parents=True, exist_ok=True)
    if config["arch"] == "bert":
        model.save_pretrained(folder, safe_serialization=True)
        tokenizer.save_pretrained(folder)
    else:
        torch.save(model.state_dict(), folder / "weights.pt")
    write_json(folder / "experiment.json", config)


def restore_checkpoint(folder, device):
    config = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    tokenizer = None
    if config["arch"] == "bert":
        model, tokenizer = open_bert(folder)
    else:
        model = build_baseline(config)
        state = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model.to(device), config, tokenizer


def save_report(out, split, labels, loss, rows):
    metrics, matrix = classification_report(rows, labels)
    write_json(out / "metrics.json", {"split": split, "loss": loss, **metrics})
    write_json(out / "confusion_matrix.json", {"labels": labels, "rows": "reference", "counts": matrix})
    write_jsonl(out / "predictions.jsonl", rows)
    write_jsonl(out / "errors.jsonl", (row for row in rows if row["reference"] != row["prediction"]))
    return {key: value for key, value in metrics.items() if key != "per_class"}
