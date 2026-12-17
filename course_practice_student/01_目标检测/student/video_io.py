"""用 OpenCV 逐帧读写，必要时经临时路径转交含中文路径的文件。"""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2


@contextmanager
def open_capture(source: Path):
    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(source))
        stack.callback(capture.release)
        if not capture.isOpened():
            directory = stack.enter_context(TemporaryDirectory(prefix="course-video-"))
            staged = Path(directory) / f"input{source.suffix}"
            shutil.copyfile(source, staged)
            capture = cv2.VideoCapture(str(staged))
            stack.callback(capture.release)
        if not capture.isOpened():
            raise ValueError(f"无法解码视频：{source}。可试用 H.264 MP4 或 MJPEG AVI，并检查路径及编码。")
        yield capture


@contextmanager
def open_writer(destination: Path, fps: float, size: tuple[int, int]):
    with TemporaryDirectory(prefix="course-video-") as directory:
        staged = Path(directory) / "output.avi"
        writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        try:
            if not writer.isOpened():
                raise RuntimeError("无法创建 MJPEG AVI，请检查 OpenCV 视频编解码支持和临时目录路径。")
            yield writer
        finally:
            writer.release()
        shutil.copyfile(staged, destination)
