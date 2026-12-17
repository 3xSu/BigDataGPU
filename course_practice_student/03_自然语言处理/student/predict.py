import argparse
import json
from pathlib import Path

import torch

from .engine import device_arg, restore_checkpoint, select_device, write_json
from .models import logits_from_batch
from .text_data import encode_texts, normalize_text


def main():
    parser = argparse.ArgumentParser(description="输入中文短句并自动分类")
    device_arg(parser)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--text", required=True, action="append", help="可重复传入多条文本")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", type=Path, help="可选的 JSON 输出文件")
    args = parser.parse_args()
    texts = [normalize_text(text) for text in args.text]
    if not all(texts) or args.top_k < 1:
        parser.error("文本不得为空，top-k 必须为正")
    device = select_device(args)
    model, config, tokenizer = restore_checkpoint(args.model, device)
    labels = config["labels"]
    model.eval()
    with torch.inference_mode():
        features = encode_texts(texts, config, tokenizer)
        logits = logits_from_batch(model, features, device)
        scores, indices = logits.softmax(dim=1).topk(min(args.top_k, len(labels)), dim=1)
    rows = []
    for text, values, ids in zip(texts, scores.cpu().tolist(), indices.cpu().tolist()):
        rows.append({"text": text, "label": labels[ids[0]], "top": [
            {"label": labels[index], "score": score} for index, score in zip(ids, values)
        ]})
    if args.out:
        write_json(args.out, rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
