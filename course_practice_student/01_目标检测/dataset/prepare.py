"""准备合成形状、COCO8 小样本或 Oxford-IIIT Pet 公开头部框。"""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import distribution
from io import BytesIO
from pathlib import Path, PurePosixPath
import random
import sys
import tarfile
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.course_io import Asset, fetch, file_digest, prepared_directory, write_json
from student.video_io import open_writer

OXFORD = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/"
ANNOTATIONS = Asset("annotations.tar.gz", (OXFORD + "annotations.tar.gz",),
                    "95a8c909bbe2e81eed6a22bccdf3f68f", "md5")
IMAGES = Asset("images.tar.gz", (OXFORD + "images.tar.gz",),
               "5c4f3ee8e5d25df40f4fd59a7f44e54c", "md5")
PET_MIRROR = Asset(
    "oxford-iiit-pet.tgz",
    ("https://fast-ai-imageclas.s3.amazonaws.com/oxford-iiit-pet.tgz",
     "https://fast-ai-imageclas.s3.us-east-1.amazonaws.com/oxford-iiit-pet.tgz"),
    "3f1b76957366427dd5c12e3d48488be28dabd99a403bdb2b5100a83b9fd162d4",
    ranged_size=811706944,
)
COCO8 = Asset("coco8.zip", ("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip",),
              "54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9")
SPLITS = ("train", "val", "test")
QUICK = (160, 48, 48)


def label(root, split, name, category, box, size):
    x0, y0, x1, y1 = box
    width, height = size
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"无效检测框：{name} {box} {size}")
    values = ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height), (x1 - x0) / width, (y1 - y0) / height)
    row = f"{category} " + " ".join(f"{value:.8f}" for value in values)
    with (root / "labels" / split / (name + ".txt")).open("a", encoding="ascii") as handle:
        handle.write(row + "\n")


def demo(root, seed):
    rng = random.Random(seed)
    counts = dict(zip(SPLITS, (24, 8, 8)))
    for split, n in counts.items():
        for index in range(n):
            name = f"{split}_{index:03d}"
            image = Image.new("RGB", (160, 160), (26, 32, 43))
            draw = ImageDraw.Draw(image)
            for category, left in enumerate((0, 80)):
                x = rng.randint(left + 5, left + 34)
                y = rng.randint(14, 105)
                side = rng.randint(26, 43)
                box = (x, y, x + side, y + side)
                if category == 0:
                    draw.rectangle(box, fill=(241, 183, 92))
                else:
                    draw.ellipse(box, fill=(79, 194, 167))
                label(root, split, name, category, (x, y, x + side + 1, y + side + 1), image.size)
            image.save(root / "images" / split / (name + ".jpg"), quality=95)
    # 用生成的测试帧制作短片，保证视频入口也可离线演练。
    with open_writer(root / "example.avi", 8.0, (160, 160)) as writer:
        for path in sorted((root / "images/test").glob("*.jpg")):
            with Image.open(path) as image:
                frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
            for _ in range(3):
                writer.write(frame)
    return counts


def coco8(root, cache, offline):
    # 固定版本自带的数据配置只用来读取 COCO 的类别顺序。
    config = distribution("ultralytics").locate_file("ultralytics/cfg/datasets/coco8.yaml")
    names = yaml.safe_load(config.read_text(encoding="utf-8"))["names"]
    counts = {}
    with ZipFile(fetch(COCO8, cache, offline)) as archive:
        for split in ("train", "val"):
            prefix = f"coco8/images/{split}/"
            members = sorted(name for name in archive.namelist() if name.startswith(prefix) and name.endswith(".jpg"))
            if len(members) != 4:
                raise ValueError(f"COCO8 {split} 应有 4 张图片")
            counts[split] = len(members)
            for member in members:
                stem = PurePosixPath(member).stem
                raw_image = archive.read(member)
                with Image.open(BytesIO(raw_image)) as image:
                    image.verify()
                raw_label = archive.read(f"coco8/labels/{split}/{stem}.txt")
                for row in raw_label.decode("ascii").splitlines():
                    category, *coordinates = row.split()
                    if int(category) not in names or len(coordinates) != 4:
                        raise ValueError(f"COCO8 标签格式异常：{stem}")
                    if not all(0 <= float(value) <= 1 for value in coordinates):
                        raise ValueError(f"COCO8 坐标超出归一化范围：{stem}")
                (root / "images" / split / (stem + ".jpg")).write_bytes(raw_image)
                (root / "labels" / split / (stem + ".txt")).write_bytes(raw_label)
        (root / "UPSTREAM_LICENSE").write_bytes(archive.read("coco8/LICENSE"))
    return names, counts


def oxford_records(annotations):
    breeds = defaultdict(list)
    listing = None
    xmls = {}
    # 顺序读 tar.gz，也支持 fast.ai 将图像和标注合在一起的归档。
    with tarfile.open(annotations, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.parts[-2:] == ("annotations", "trainval.txt"):
                with archive.extractfile(member) as handle:
                    listing = handle.read().decode("utf-8").splitlines()
            elif path.parts[-3:-1] == ("annotations", "xmls") and path.suffix == ".xml":
                with archive.extractfile(member) as handle:
                    xmls[path.stem] = ElementTree.parse(handle).getroot()
    if listing is None:
        raise ValueError("归档缺少 Oxford 的 annotations/trainval.txt")
    # 官方分类 test 集没有公开的头部 XML。本课从公开框样本重新划分。
    for row in listing:
        if not row.strip() or row.lstrip().startswith("#"):
            continue
        name, breed, species, _ = row.split()
        if name not in xmls:
            continue
        xml = xmls[name]
        box = xml.find("object/bndbox")
        if box is None:
            continue
        coords = tuple(int(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax"))
        size = (int(xml.findtext("size/width")), int(xml.findtext("size/height")))
        if species not in {"1", "2"} or min(size) <= 0:
            raise ValueError(f"无效类别或尺寸：{name}")
        breeds[breed].append((name, int(species) - 1, coords, size))
    if len(breeds) != 37:
        raise ValueError(f"预期 37 个品种，找到 {len(breeds)}")
    return breeds


def pet_split(breeds, profile, seed):
    rng = random.Random(seed)
    grouped = {split: [] for split in SPLITS}
    for _, items in sorted(breeds.items()):
        rng.shuffle(items)
        held_out = max(1, round(0.15 * len(items)))
        grouped["test"].append(items[:held_out])
        grouped["val"].append(items[held_out:2 * held_out])
        grouped["train"].append(items[2 * held_out:])
    selected = {}
    for split, limit in zip(SPLITS, QUICK):
        # 轮流从各品种取样，快速版也覆盖所有品种。
        groups = grouped[split]
        ordered = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]
        for name, category, coords, size in (ordered[:limit] if profile == "quick" else ordered):
            if name in selected:
                raise ValueError(f"样本重复：{name}")
            selected[name] = (split, category, coords, size)
    return selected


def oxford(root, annotations, images, profile, seed):
    records = pet_split(oxford_records(annotations), profile, seed)
    seen = set()
    fingerprints = {}
    skipped = {}
    counts = Counter()
    with tarfile.open(images, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".jpg" or path.stem not in records:
                continue
            if path.stem in seen:
                raise ValueError(f"归档图像重复：{path}")
            seen.add(path.stem)
            split, category, (x0, y0, x1, y1), size = records[path.stem]
            with archive.extractfile(member) as handle:
                raw = handle.read()
            try:
                with Image.open(BytesIO(raw)) as image:
                    if image.size != size:
                        raise ValueError(f"图像和 XML 尺寸不一致 {image.size} / {size}")
                    rgb = image.convert("RGB")
            except (OSError, ValueError) as error:
                skipped[path.stem] = str(error)
                continue
            # VOC XML 的起点从 1 计数。以半开区间转换为归一化坐标。
            label(root, split, path.stem, category, (x0 - 1, y0 - 1, x1, y1), size)
            rgb.thumbnail((640, 640))
            target = root / "images" / split / path.name
            rgb.save(target, quality=92)
            # 不同文件名也可能指向相同图像。检查去除元数据后的训练输入。
            fingerprint = file_digest(target)
            previous = fingerprints.setdefault(fingerprint, (split, path.name))
            if previous[0] != split:
                raise ValueError(f"Oxford 跨分区图像重复：{previous[0]}/{previous[1]} 与 {split}/{path.name}")
            counts[split, category] += 1
    if len(seen) != len(records):
        raise ValueError(f"归档缺少所需图像：{sorted(set(records) - seen)[:10]}")
    if any(counts[split, category] == 0 for split in SPLITS for category in (0, 1)):
        raise ValueError("各 split 必须包含猫头和狗头图像")
    write_json(root / "skipped_images.json", skipped)
    return {split: {category: counts[split, index] for index, category in enumerate(("cat_head", "dog_head"))}
            for split in SPLITS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["demo", "coco8", "oxford"], default="demo")
    parser.add_argument("--profile", choices=["quick", "full"], default="quick")
    parser.add_argument("--pet-source", choices=["fastai", "official"], default="fastai",
                        help="Oxford 图像及标注的下载来源")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    name = f"oxford-{args.profile}" if args.dataset == "oxford" else args.dataset
    destination = args.out or Path("dataset/prepared") / name
    splits = ("train", "val") if args.dataset == "coco8" else SPLITS
    with prepared_directory(destination) as root:
        for split in splits:
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        if args.dataset == "demo":
            names, counts = ["square", "circle"], demo(root, args.seed)
        elif args.dataset == "coco8":
            names, counts = coco8(root, args.cache, args.offline)
        else:
            names = ["cat_head", "dog_head"]
            if args.pet_source == "fastai":
                annotations = images = fetch(PET_MIRROR, args.cache, args.offline)
            else:
                annotations = fetch(ANNOTATIONS, args.cache, args.offline)
                images = fetch(IMAGES, args.cache, args.offline)
            counts = oxford(root, annotations, images, args.profile, args.seed)
        config = {split: f"images/{split}" for split in splits}
        config["names"] = names
        (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        source = args.pet_source if args.dataset == "oxford" else args.dataset
        write_json(root / "manifest.json", {
            "dataset": name, "source": source, "seed": args.seed, "counts": counts, "labels": names,
        })
    print(f"{destination / 'data.yaml'}  {counts}")


if __name__ == "__main__":
    main()
