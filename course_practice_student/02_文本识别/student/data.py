import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from .crnn import HEIGHT, STRIDE, TO_ID


def image_tensor(path, width, resize):
    with Image.open(path) as original:
        image = original.convert("L")
        # 拉伸改变字符宽高比，pad 按比例缩放并在右侧补白。
        usable = max(STRIDE, min(width, round(image.width * HEIGHT / image.height))) if resize == "pad" else width
        canvas = Image.new("L", (width, HEIGHT), 255)
        canvas.paste(image.resize((usable, HEIGHT), Image.Resampling.BILINEAR), (0, 0))
    pixels = np.array(canvas, dtype=np.float32)
    return torch.from_numpy((255 - pixels) / 255.0).unsqueeze(0), usable // STRIDE


class NumberImages(Dataset):
    def __init__(self, root, split, width, resize):
        self.root = Path(root)
        self.width = width
        self.resize = resize
        with (self.root / f"{split}.jsonl").open(encoding="utf-8") as handle:
            self.rows = [json.loads(line) for line in handle if line.strip()]
        if not self.rows:
            raise ValueError(f"{split} 不能为空")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        text = row["text"]
        if not text or any(char not in TO_ID for char in text):
            raise ValueError(f"标签必须为非空数字串：{row['image']}")
        image, length = image_tensor(self.root / row["image"], self.width, self.resize)
        minimum = len(text) + sum(left == right for left, right in zip(text, text[1:]))
        if length < minimum:
            raise ValueError(f"CTC 时间步不足：{row['image']}，需要 {minimum}，实际 {length}。")
        return image, length, [TO_ID[char] for char in text], text, row["image"]


def collate(rows):
    images, lengths, sequences, texts, names = zip(*rows)
    return (
        torch.stack(images), torch.tensor(lengths),
        torch.tensor([index for seq in sequences for index in seq], dtype=torch.long),
        torch.tensor([len(seq) for seq in sequences]), texts, names,
    )


def loader(root, split, config, batch, seed=42):
    data = NumberImages(root, split, config["width"], config["resize"])
    return DataLoader(
        data, batch_size=batch, shuffle=split == "train", num_workers=0, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
