import argparse
from pathlib import Path

from .detector import add_data_args, dataset_path, model_and_device, validation


def main():
    parser = argparse.ArgumentParser(description="对标注数据计算 Precision、Recall 和 mAP")
    add_data_args(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    dataset_path(args.data, args.split)
    model, device = model_and_device(args)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    validation(model, args, device, out, args.split)


if __name__ == "__main__":
    main()
