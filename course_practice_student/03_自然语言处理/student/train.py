import argparse
import csv
import json
from pathlib import Path

import torch

from .engine import classification_report, device_arg, restore_checkpoint, run_epoch
from .engine import save_checkpoint, save_report, select_device, write_json
from .models import build_baseline, open_bert
from .text_data import load_rows, make_loader, vocab_from_train


def main():
    parser = argparse.ArgumentParser(description="训练 TextCNN / BiLSTM，或微调中文 BERT")
    device_arg(parser)
    parser.add_argument("--arch", choices=["textcnn", "bilstm", "bert"], default="textcnn")
    parser.add_argument("--bert-dir", type=Path, default=Path("dataset/raw/bert-base-chinese"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--embedding", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.embedding, args.hidden) < 1 or not 4 <= args.max_len <= 512:
        parser.error("epochs、batch、embedding、hidden 必须为正，max-len 的范围为 4–512")
    if not 0 <= args.dropout < 1 or args.lr is not None and args.lr <= 0:
        parser.error("dropout 必须在 [0,1)，学习率必须为正")
    device = select_device(args, args.seed)
    labels = json.loads((args.data / "labels.json").read_text(encoding="utf-8"))
    train_rows = load_rows(args.data, "train", labels)
    val_rows = load_rows(args.data, "val", labels)
    is_bert = args.arch == "bert"
    config = {
        "arch": args.arch, "labels": labels, "max_len": args.max_len,
        "embedding": args.embedding, "hidden": args.hidden, "dropout": args.dropout,
    }
    tokenizer = None
    if is_bert:
        model, tokenizer = open_bert(args.bert_dir, labels)
    else:
        config["vocab"] = vocab_from_train(train_rows)
        model = build_baseline(config)
    model.to(device)
    lr = args.lr if args.lr is not None else (2e-5 if is_bert else 1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    train_batches = make_loader(train_rows, config, tokenizer, args.batch, shuffle=True, seed=args.seed)
    val_batches = make_loader(val_rows, config, tokenizer, args.batch)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "lr": lr, "device": str(device), "model_parameters": sum(param.numel() for param in model.parameters()),
    })
    best_score = (-1.0, float("-inf"))
    folder = args.out / "best"
    with (args.out / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        history = csv.writer(handle)
        history.writerow(["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"])
        for epoch in range(1, args.epochs + 1):
            train_loss, _ = run_epoch(model, train_batches, device, labels, optimizer)
            val_loss, rows = run_epoch(model, val_batches, device, labels)
            metrics, _ = classification_report(rows, labels)
            score = (metrics["macro_f1"], -val_loss)
            history.writerow([epoch, train_loss, val_loss, metrics["accuracy"], score[0]])
            handle.flush()
            print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_acc={metrics['accuracy']:.4f} val_macro_f1={score[0]:.4f}", flush=True)
            if score > best_score:
                best_score = score
                save_checkpoint(folder, config, model, tokenizer)
    # 释放训练期的优化器状态，再恢复验证集最优权重。
    del model, optimizer
    model, _, _ = restore_checkpoint(folder, device)
    loss, rows = run_epoch(model, val_batches, device, labels)
    save_report(args.out, "val", labels, loss, rows)


if __name__ == "__main__":
    main()
