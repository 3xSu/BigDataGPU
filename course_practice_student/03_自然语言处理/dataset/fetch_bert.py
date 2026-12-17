"""下载并校验 google-bert/bert-base-chinese 指定修订的安全张量权重。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.course_io import Asset, fetch

REVISION = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"
BASE = f"https://huggingface.co/google-bert/bert-base-chinese/resolve/{REVISION}/"
FILES = {
    "config.json": "88af762cfb15fa9ce183c84dcbfdc9d635196ba635dfe81f265fdd21d67f4c4c",
    "tokenizer.json": "55c5edcfb8936895e019b2d8f97dcb547734f25b29f95009155f4c8c15649aae",
    "tokenizer_config.json": "0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8",
    "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
    "model.safetensors": "3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("dataset/raw/bert-base-chinese"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for name, checksum in FILES.items():
        fetch(Asset(name, (BASE + name,), checksum), args.cache, args.offline)
    print(f"BERT 权重和分词文件已校验：{args.cache}")


if __name__ == "__main__":
    main()
