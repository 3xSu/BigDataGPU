"""三个数据准备脚本共用的下载、校验和写入工具。"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Asset:
    name: str
    urls: tuple[str, ...]
    checksum: str
    algorithm: str = "sha256"
    ranged_size: int | None = None


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def copy_download(url: str, partial: Path, ranged_size: int | None):
    headers = {"User-Agent": "Course-Practice/1.0"}
    with partial.open("wb") as handle:
        if ranged_size is None:
            with urlopen(Request(url, headers=headers), timeout=45) as response:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            return

        # 大归档的 S3 镜像支持 Range，避免单个请求长时间占据连接。
        chunk = 16 * 1024 * 1024
        for index, first in enumerate(range(0, ranged_size, chunk)):
            last = min(first + chunk, ranged_size) - 1
            separator = "&" if "?" in url else "?"
            request = Request(f"{url}{separator}part={index}", headers=headers | {"Range": f"bytes={first}-{last}"})
            with urlopen(request, timeout=60) as response:
                expected = f"bytes {first}-{last}/{ranged_size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"镜像返回的下载区间不匹配：{first}–{last}")
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            if handle.tell() != last + 1:
                raise ValueError(f"镜像返回的字节数不匹配：{first}–{last}")


def fetch(asset: Asset, cache: Path, offline: bool = False) -> Path:
    """已通过校验的缓存可直接复用。下载失败时不会留下同名残缺文件。"""
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / asset.name
    if target.exists():
        if file_digest(target, asset.algorithm) != asset.checksum:
            raise ValueError(f"文件校验失败，请移走损坏文件后重试：{target}")
        return target
    if offline:
        raise FileNotFoundError(f"离线模式缺少文件：{target}")

    errors = []
    with TemporaryDirectory(dir=cache, prefix="download-") as temporary:
        partial = Path(temporary) / asset.name
        for url in asset.urls:
            for _ in range(2):
                try:
                    print(f"Downloading {asset.name} from {url}", flush=True)
                    copy_download(url, partial, asset.ranged_size)
                    if file_digest(partial, asset.algorithm) != asset.checksum:
                        raise ValueError("文件摘要与预期不符")
                    partial.replace(target)
                    return target
                except (OSError, URLError, ValueError) as error:
                    errors.append(f"{url} ({error})")
    raise RuntimeError(f"无法获取 {asset.name}。可将官方文件手工放入 {cache}。\n" + "\n".join(errors))


@contextmanager
def prepared_directory(destination: Path):
    """完整预处理后才发布目录。实验数据目录已存在时保留原内容。"""
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"数据输出目录已存在，请换一个目录：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix="prepare-") as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        yield staging
        staging.rename(destination)


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
