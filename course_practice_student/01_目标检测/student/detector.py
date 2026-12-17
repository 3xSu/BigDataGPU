"""课程适配层。模型结构、训练器、NMS 与 AP 计算使用 Ultralytics。"""

import argparse
import os
from pathlib import Path
import shutil
import sys

from matplotlib import get_data_path
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent))
if "YOLO_CONFIG_DIR" not in os.environ:
    config_dir = PROJECT / ".ultralytics"
    config_dir.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO, settings
from ultralytics.utils import USER_CONFIG_DIR

from _shared.course_io import write_json
from _shared.torch_runtime import device_arg, select_device


def model_and_device(args):
    device = select_device(args, getattr(args, "seed", None))
    settings.update({"sync": False, "wandb": False, "mlflow": False, "comet": False})
    # 数据集类别名为 ASCII。为上游的字体检查提供 Matplotlib 自带的离线备用字体。
    font = USER_CONFIG_DIR / "Arial.ttf"
    if not font.is_file():
        shutil.copyfile(Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf", font)
    model = YOLO(str(args.weights.resolve(strict=True)) if args.weights else args.model)
    return model, "cpu" if device.type == "cpu" else device.index


def add_runtime_args(parser):
    device_arg(parser)
    parser.add_argument("--imgsz", type=int, default=160)


def add_data_args(parser):
    add_runtime_args(parser)
    parser.add_argument("--data", type=Path, required=True, help="数据集 YAML")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="实验输出目录，必须是新目录")


def dataset_path(path, *required_splits):
    path = path.resolve(strict=True)
    contents = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(contents, dict) or "download" in contents:
        raise ValueError("请使用课程预处理生成的本地 YAML，且其中不得包含下载指令。")
    for split in required_splits:
        if not contents.get(split):
            raise ValueError(f"数据集缺少 {split} 分区。COCO8 只有 train 和 val。")
    return str(path)


def validation(model, args, device, out, split):
    metrics = model.val(
        data=dataset_path(args.data, split), split=split, imgsz=args.imgsz,
        batch=args.batch, device=device, workers=0, plots=False,
        project=str(out.parent), name=out.name, exist_ok=True,
    )
    box = metrics.box
    result = {
        "split": split, "precision": float(box.mp), "recall": float(box.mr),
        "map50": float(box.map50), "map50_95": float(box.map),
        "class_ap50_95": {
            metrics.names[int(class_id)]: float(ap)
            for class_id, ap in zip(box.ap_class_index, box.ap)
        },
    }
    write_json(out / "metrics.json", result)
    print(result)
    return result


def train_parser():
    parser = argparse.ArgumentParser(description="训练或微调 YOLO11")
    add_data_args(parser)
    parser.add_argument("--model", choices=["yolo11n.yaml", "yolo11s.yaml"], default="yolo11n.yaml")
    parser.add_argument("--weights", type=Path, help="可选的本地预训练权重，优先于 --model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.003, help="AdamW 的初始学习率")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def train(args):
    if args.epochs < 1 or args.batch < 2 or args.lr <= 0:
        raise ValueError("训练需要 --epochs ≥ 1、--batch ≥ 2 和正的学习率")
    data = dataset_path(args.data, "train", "val")
    model, device = model_and_device(args)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # 固定优化器，保证初始学习率可以作为单一对照变量。
    # 关闭跨样本增强，便于学生先读清楚原始图像与标签的对应关系。
    model.train(
        data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
        optimizer="AdamW", lr0=args.lr, seed=args.seed, workers=0, amp=False,
        nbs=args.batch, warmup_epochs=0.0,
        mosaic=0.0, mixup=0.0, cache=False, plots=False, val=True,
        project=str(out.parent), name=out.name, exist_ok=True,
    )
    best = out / "weights" / "best.pt"
    validation(YOLO(str(best)), args, device, out, "val")
    return best
