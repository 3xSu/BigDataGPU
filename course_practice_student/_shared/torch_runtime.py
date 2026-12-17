"""一致的设备选择与随机种子。"""

import random

import torch


def device_arg(parser):
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:编号")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU 线程数")


def select_device(args, seed=None):
    if args.threads < 1:
        raise ValueError("--threads 必须大于零")
    torch.set_num_threads(args.threads)
    requested = args.device
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("请选择 cpu 或 cuda")
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA 设备 {index} 不可用。请检查 PyTorch wheel 和驱动，或使用 --device cpu。")
        device = torch.device("cuda", index)
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
    return device
