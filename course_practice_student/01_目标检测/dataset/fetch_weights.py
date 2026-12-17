import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.course_io import Asset, fetch

YOLO11N = Asset(
    "yolo11n.pt",
    ("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",),
    "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
)


def main():
    parser = argparse.ArgumentParser(description="获取并校验官方 YOLO11n 权重")
    parser.add_argument("--cache", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(fetch(YOLO11N, args.cache, args.offline))


if __name__ == "__main__":
    main()
