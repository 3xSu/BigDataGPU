import argparse
from pathlib import Path

from .data import loader
from .engine import device_arg, load_checkpoint, run_epoch, save_report, select_device


def main():
    parser = argparse.ArgumentParser(description="计算 CTC loss、整串正确率和 CER")
    device_arg(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    device = select_device(args)
    model, config = load_checkpoint(args.weights, device)
    metrics, rows = run_epoch(model, loader(args.data, args.split, config, args.batch), device)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"split": args.split, **metrics}
    save_report(args.out, report, rows)
    print(report)


if __name__ == "__main__":
    main()
