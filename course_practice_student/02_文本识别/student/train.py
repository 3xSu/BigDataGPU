import argparse
import csv
from pathlib import Path

import torch

from .crnn import CRNN
from .data import loader
from .engine import device_arg, load_checkpoint, run_epoch, save_report, select_device, write_json


def main():
    parser = argparse.ArgumentParser(description="训练 CRNN + CTC")
    device_arg(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--resize", choices=["pad", "stretch"], default="pad")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.hidden, args.layers) < 1 or args.width < 32 or args.width % 4:
        parser.error("轮数、批量、模型维度须为正，width 须为不小于 32 的 4 的倍数")
    device = select_device(args, args.seed)
    config = {"width": args.width, "resize": args.resize, "hidden": args.hidden, "layers": args.layers}
    train_batches = loader(args.data, "train", config, args.batch, args.seed)
    val_batches = loader(args.data, "val", config, args.batch, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", vars(args) | {"data": str(args.data), "out": str(args.out)})
    model = CRNN(args.hidden, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_cer = float("inf")
    path = args.out / "best.pt"
    with (args.out / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        history = csv.writer(handle)
        history.writerow(["epoch", "train_loss", "val_loss", "val_exact_accuracy", "val_cer"])
        for epoch in range(1, args.epochs + 1):
            train, _ = run_epoch(model, train_batches, device, optimizer)
            val, _ = run_epoch(model, val_batches, device)
            record = [epoch, train["loss"], val["loss"], val["exact_accuracy"], val["cer"]]
            history.writerow(record)
            handle.flush()
            print(f"epoch={epoch} train_loss={train['loss']:.4f} val_loss={val['loss']:.4f} "
                  f"val_acc={val['exact_accuracy']:.4f} val_cer={val['cer']:.4f}", flush=True)
            if val["cer"] < best_cer:
                best_cer = val["cer"]
                torch.save({"config": config, "model": model.state_dict()}, path)
    model, _ = load_checkpoint(path, device)
    metrics, rows = run_epoch(model, val_batches, device)
    save_report(args.out, {"split": "val", **metrics}, rows)


if __name__ == "__main__":
    main()
