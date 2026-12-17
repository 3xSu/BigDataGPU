import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .detector import add_runtime_args, model_and_device
from .video_io import open_capture, open_writer

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def detect(model, image, args, device):
    # 使用 BGR 数组调用模型，OpenCV 文件读取与中文路径解耦。
    result = model.predict(
        image, device=device, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False,
    )[0]
    boxes = result.boxes.cpu()
    detections = [
        {"class_id": int(cls), "class": result.names[int(cls)], "confidence": score, "xyxy": xyxy}
        for cls, score, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
    ]
    return result.plot(), detections


def predict_video(model, source, args, device, handle):
    with open_capture(source) as capture:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"无法读取视频首帧：{source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 12.0
        height, width = frame.shape[:2]
        with open_writer(args.out / "annotated.avi", fps, (width, height)) as writer:
            number = 0
            while ok:
                annotated, detections = detect(model, frame, args, device)
                writer.write(annotated)
                handle.write(json.dumps({"frame": number, "detections": detections}, ensure_ascii=False) + "\n")
                number += 1
                if args.max_frames and number >= args.max_frames:
                    break
                ok, frame = capture.read()
    return number


def main():
    parser = argparse.ArgumentParser(description="图片或视频目标检测，保存可视化与逐帧 JSONL")
    add_runtime_args(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-frames", type=int, default=0, help="视频帧上限，0 表示全部")
    args = parser.parse_args()
    if not 0 < args.conf < 1 or not 0 < args.iou <= 1 or args.max_frames < 0:
        parser.error("需要 0 < conf < 1、0 < iou ≤ 1，且 max-frames ≥ 0")
    source = args.source.resolve(strict=True)
    suffix = source.suffix.lower()
    if suffix not in IMAGES | VIDEOS:
        parser.error("请选择支持的图片或视频格式，例如 .jpg、.png、.avi 或 .mp4")
    model, device = model_and_device(args)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "detections.jsonl").open("w", encoding="utf-8") as handle:
        if suffix in VIDEOS:
            count = predict_video(model, source, args, device, handle)
        else:
            image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法解码图片：{source}")
            annotated, detections = detect(model, image, args, device)
            ok, encoded = cv2.imencode(".jpg", annotated)
            if not ok:
                raise RuntimeError("无法编码检测结果")
            encoded.tofile(args.out / "annotated.jpg")
            handle.write(json.dumps({"image": source.name, "detections": detections}, ensure_ascii=False) + "\n")
            count = 1
    print(f"处理 {count} 张图片或帧。输出：{args.out}")


if __name__ == "__main__":
    main()
