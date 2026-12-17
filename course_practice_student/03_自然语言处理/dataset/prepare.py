"""准备 Amazon MASSIVE 中文场景分类数据，或生成离线演练样本。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.course_io import Asset, fetch, prepared_directory, write_json, write_jsonl
from student.text_data import normalize_text

ASSET = Asset(
    "amazon-massive-dataset-1.1.tar.gz",
    ("https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",),
    "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577",
)
PARTITIONS = {"train": "train", "dev": "val", "test": "test"}
EXPECTED = {"train": 11514, "dev": 2033, "test": 2974}
QUOTAS = {"train": 32, "val": 8, "test": 10}


def massive(archive_path):
    rows = defaultdict(list)
    original_counts = Counter()
    seen_ids = set()
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if member.name != "1.1/data/zh-CN.jsonl" or not member.isfile():
                continue
            with archive.extractfile(member) as handle:
                for line in handle:
                    raw = json.loads(line)
                    name, label = raw["id"], raw["scenario"]
                    text, partition = normalize_text(raw["utt"]), raw["partition"]
                    if raw["locale"] != "zh-CN" or partition not in PARTITIONS or not text or not label:
                        raise ValueError(f"MASSIVE 样本格式异常：{name}")
                    if name in seen_ids:
                        raise ValueError(f"MASSIVE 样本 id 重复：{name}")
                    seen_ids.add(name)
                    original_counts[partition] += 1
                    rows[PARTITIONS[partition]].append({"id": name, "text": text, "label": label})
            break
    if original_counts != EXPECTED:
        raise ValueError(f"原始中文分区数量异常：{original_counts}")
    labels_by_text = defaultdict(set)
    for partition_rows in rows.values():
        for row in partition_rows:
            labels_by_text[row["text"]].add(row["label"])
    # 同一句话同标签保留一条，优先保留测试、验证样本；冲突标签全部剔除。
    seen_text = set()
    cleaned = {}
    for split in ("test", "val", "train"):
        selected = []
        for row in rows[split]:
            text = row["text"]
            if text not in seen_text and len(labels_by_text[text]) == 1:
                selected.append(row)
                seen_text.add(text)
        cleaned[split] = selected
    return cleaned, dict(original_counts)


def balanced_subset(rows, quota, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    selected = []
    for _, group in sorted(groups.items()):
        rng.shuffle(group)
        selected.extend(group[:quota])
    rng.shuffle(selected)
    return selected


def demo():
    # 三个分区使用不同槽位取值。短句为课程自编。
    patterns = {
        "alarm": ("给我设置{}的闹钟", "请在{}提醒我起床", "帮我取消{}的闹钟"),
        "music": ("播放{}的音乐", "我想听{}的歌曲", "把{}的专辑放一遍"),
        "weather": ("查询{}的天气", "今天{}会下雨吗", "告诉我{}的气温"),
        "calendar": ("把{}会议加到日历", "查询{}的日程安排", "删除{}的日历事件"),
    }
    slots = {
        "alarm": ("早上七点,午后两点,晚上九点,工作日六点,明早八点,下周一,明晚十一点,周六五点",
                  "今晚十点,周日上午", "明早五点,周五中午"),
        "music": ("摇滚,流行,古典,爵士,电影原声,民谣,钢琴,校园乐队",
                  "电子乐,交响乐", "儿歌,轻音乐"),
        "weather": ("北京,上海,广州,青岛,成都,杭州,苏州,西安", "深圳,南京", "厦门,兰州"),
        "calendar": ("采购,教学,运营,财务,研发,面试,设计,复盘", "售后,市场", "项目启动,月度总结"),
    }
    rows = {}
    for offset, split in enumerate(("train", "val", "test")):
        rows[split] = []
        for label, templates in patterns.items():
            for value in slots[label][offset].split(","):
                for template in templates:
                    rows[split].append({
                        "id": f"{split}-{len(rows[split])}", "text": template.format(value), "label": label,
                    })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["demo", "quick", "full"], default="demo")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    destination = args.out or Path("dataset/prepared") / args.profile
    is_demo = args.profile == "demo"
    rows, original = (demo(), None) if is_demo else massive(fetch(ASSET, args.cache, args.offline))
    after_dedup = {split: len(items) for split, items in rows.items()}
    if args.profile == "quick":
        rng = random.Random(args.seed)
        rows = {split: balanced_subset(rows[split], quota, rng) for split, quota in QUOTAS.items()}
    labels = sorted({row["label"] for row in rows["train"]})
    if len(labels) != (4 if is_demo else 18):
        raise ValueError("训练数据类别数异常")
    counts = {}
    with prepared_directory(destination) as root:
        for split, items in rows.items():
            counts[split] = dict(sorted(Counter(row["label"] for row in items).items()))
            if set(counts[split]) != set(labels):
                raise ValueError(f"{split} 类别覆盖不全")
            write_jsonl(root / f"{split}.jsonl", items)
        write_json(root / "labels.json", labels)
        write_json(root / "manifest.json", {
            "source": "course examples" if is_demo else "Amazon MASSIVE 1.1 zh-CN",
            "profile": args.profile, "seed": args.seed, "original_counts": original,
            "deduplicated_counts": after_dedup, "counts_by_label": counts,
        })
    print(f"{destination}  " + ", ".join(f"{split}={len(items)}" for split, items in sorted(rows.items())))


if __name__ == "__main__":
    main()
