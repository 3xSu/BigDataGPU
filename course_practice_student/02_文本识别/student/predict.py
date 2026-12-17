import argparse
import json
from pathlib import Path

import torch

from .crnn import greedy_decode
from .data import image_tensor
from .engine import device_arg, load_checkpoint, select_device, write_json


def main():
    parser = argparse.ArgumentParser(description="识别已裁切的单行数字串图像")
    device_arg(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="可选的 JSON 输出文件")
    args = parser.parse_args()
    device = select_device(args)
    model, config = load_checkpoint(args.weights, device)
    model.eval()
    image, length = image_tensor(args.image, config["width"], config["resize"])
    lengths = torch.tensor([length])
    with torch.inference_mode():
        probs = model(image.unsqueeze(0).to(device), lengths).log_softmax(dim=2)
        prediction = greedy_decode(probs.cpu(), lengths)[0]
    result = {"image": args.image.name, "prediction": prediction}
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
