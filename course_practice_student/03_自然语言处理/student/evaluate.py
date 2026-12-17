import argparse
from pathlib import Path

from .engine import device_arg, restore_checkpoint, run_epoch, save_report, select_device
from .text_data import load_rows, make_loader


def main():
    parser = argparse.ArgumentParser(description="计算 Accuracy、Macro-F1 并导出错误案例")
    device_arg(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="训练输出的 best 目录")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = select_device(args)
    model, config, tokenizer = restore_checkpoint(args.model, device)
    labels = config["labels"]
    samples = load_rows(args.data, args.split, labels)
    batches = make_loader(samples, config, tokenizer, args.batch)
    loss, rows = run_epoch(model, batches, device, labels)
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = save_report(args.out, args.split, labels, loss, rows)
    print({"split": args.split, "loss": loss, **metrics})


if __name__ == "__main__":
    main()
