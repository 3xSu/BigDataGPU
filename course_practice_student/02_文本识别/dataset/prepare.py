"""把独立划分的 MNIST 手写字形合成为多字符数字串。"""

import argparse
import gzip
from pathlib import Path
import random
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.course_io import Asset, fetch, prepared_directory, write_json, write_jsonl

FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
MIRRORS = ("https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/")
SPLITS = ("train", "val", "test")
SIZES = {"demo": (160, 40, 40), "quick": (1200, 240, 240), "full": (20000, 2000, 3000)}


def read_mnist(paths, prefix, count):
    with gzip.open(paths[f"{prefix}-images-idx3-ubyte.gz"], "rb") as handle:
        header = struct.unpack(">4I", handle.read(16))
        pixels = np.frombuffer(handle.read(), dtype=np.uint8)
    with gzip.open(paths[f"{prefix}-labels-idx1-ubyte.gz"], "rb") as handle:
        label_header = struct.unpack(">2I", handle.read(8))
        labels = np.frombuffer(handle.read(), dtype=np.uint8)
    if header != (2051, count, 28, 28) or label_header != (2049, count):
        raise ValueError(f"MNIST IDX 头部异常：{prefix}")
    if pixels.size != count * 28 * 28 or labels.size != count or set(labels.tolist()) != set(range(10)):
        raise ValueError(f"MNIST IDX 数据长度或类别异常：{prefix}")
    return pixels.reshape(count, 28, 28), labels


def source_glyphs(cache, offline, seed):
    paths = {name: fetch(Asset(name, tuple(base + name for base in MIRRORS), check), cache, offline)
             for name, check in FILES.items()}
    train_images, train_labels = read_mnist(paths, "train", 60000)
    test_images, test_labels = read_mnist(paths, "t10k", 10000)
    permutation = np.random.default_rng(seed).permutation(len(train_labels))
    return {
        "train": (train_images, train_labels, permutation[:50000], "train"),
        "val": (train_images, train_labels, permutation[50000:], "train"),
        "test": (test_images, test_labels, np.arange(len(test_labels)), "t10k"),
    }


def draw_demo(text, rng):
    canvas = Image.new("L", (24 * len(text) + 12, 36), 255)
    draw = ImageDraw.Draw(canvas)
    for index, char in enumerate(text):
        font = ImageFont.load_default(size=rng.randint(24, 28))
        draw.text((6 + 24 * index, 16 + rng.randint(-2, 2)), char, 20, font=font, anchor="lm")
    return canvas


def compose_glyphs(images, indices, rng):
    tiles = []
    for index in indices:
        glyph = Image.fromarray(images[index])
        bounds = glyph.getbbox()
        if bounds is None:
            raise ValueError(f"MNIST 字形没有笔画：{index}")
        glyph = glyph.crop(bounds)
        height = rng.randint(21, 27)
        width = max(3, min(29, round(glyph.width * height / glyph.height)))
        tile = glyph.resize((width, height), Image.Resampling.BILINEAR)
        tiles.append(tile)
    # 亮背景、暗笔画，字符之间保留少量间隔。
    gaps = [rng.randint(1, 4) for _ in tiles]
    canvas = Image.new("L", (8 + sum(tile.width + gap for tile, gap in zip(tiles, gaps)), 36), 255)
    x = 4
    for tile, gap in zip(tiles, gaps):
        canvas.paste(tile.point(lambda value: 255 - value), (x, rng.randint(2, 36 - tile.height - 2)))
        x += tile.width + gap
    return canvas


def generate_split(root, split, count, rng, source=None):
    image_dir = root / "images" / split
    image_dir.mkdir(parents=True)
    if source:
        images, labels, pool, origin = source
        groups = {digit: pool[labels[pool] == digit].tolist() for digit in range(10)}
        if any(not group for group in groups.values()):
            raise ValueError(f"{split} 字形池缺少类别")
    rows = []
    for index in range(count):
        digits = [rng.randrange(10) for _ in range(rng.randint(2, 6))]
        if index % 5 == 0:
            digits[1] = digits[0]  # 确保包含连续重复字符，便于观察 CTC blank。
        text = "".join(map(str, digits))
        filename = f"images/{split}/{index:05d}.png"
        row = {"image": filename, "text": text}
        if source:
            ids = [rng.choice(groups[digit]) for digit in digits]
            image = compose_glyphs(images, ids, rng)
            row.update({"glyph_partition": origin, "glyph_indices": ids})
        else:
            image = draw_demo(text, rng)
        image.save(root / filename)
        rows.append(row)
    write_jsonl(root / f"{split}.jsonl", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=list(SIZES), default="demo")
    parser.add_argument("--train-count", type=int, help="仅覆盖训练图像数量，验证和测试沿用所选档位")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    name = args.profile
    counts = dict(zip(SPLITS, SIZES[args.profile]))
    if args.train_count is not None:
        if args.train_count < 1:
            parser.error("--train-count 必须大于零")
        counts["train"] = args.train_count
        name += f"-train{args.train_count}"
    destination = args.out or Path("dataset/prepared") / name
    real = args.profile != "demo"
    source = source_glyphs(args.cache, args.offline, args.seed) if real else {}
    with prepared_directory(destination) as root:
        for offset, (split, count) in enumerate(counts.items()):
            generate_split(root, split, count, random.Random(args.seed + offset), source.get(split))
        write_json(root / "manifest.json", {
            "profile": args.profile, "source": "MNIST" if real else "synthetic digits",
            "seed": args.seed, "alphabet": "0123456789", "counts": counts,
        })
    print(f"{destination}  {counts}")


if __name__ == "__main__":
    main()
