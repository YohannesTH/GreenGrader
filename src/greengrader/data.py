"""UNICAMP metadata, group-wise splits, and composite tray photos.

Composites paste real cropped beans onto a new background. They are not field
photos. The paste uses only beans from one split, so a test scene never
contains a train bean.
"""

from __future__ import annotations

import csv
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from greengrader.labels import IN_SCOPE, UNICAMP_LABELS
from greengrader.vision import prepare, segment_beans

FILENAME_RE = re.compile(r"grain-label=(\d+)-sample=(\d+)-face=(\d+)-overflow=(\w+)", re.IGNORECASE)
RAW_DIR_NAME = Path("data/raw/unicamp")


def metadata_path(raw_dir: Path) -> Path:
    return raw_dir / "grains_metadata.tab"


def load_metadata(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            name = row["image"].strip().strip('"')
            match = FILENAME_RE.search(name)
            if match is None:
                raise ValueError(f"Unexpected image name: {name}")
            label = int(row["label"])
            rows.append(
                {
                    "image": name,
                    "group": int(row["group"]),
                    "label": label,
                    "source_name": UNICAMP_LABELS[label],
                    "target": IN_SCOPE.get(label),
                    "face": int(match.group(3)),
                    "sample": int(match.group(2)),
                    "overflow": match.group(4),
                }
            )
    return rows


def assign_splits(
    rows: list[dict],
    *,
    seed: int = 2026,
    fracs: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[int, str]:
    """Split by bean group, stratified on the source label.

    Both faces of a bean share a group id in this metadata, so they stay in
    the same split. Images are not split independently.
    """
    rng = np.random.default_rng(seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    seen = set()
    for row in rows:
        if row["group"] in seen:
            continue
        seen.add(row["group"])
        by_label[int(row["label"])].append(int(row["group"]))
    split_of: dict[int, str] = {}
    for groups in by_label.values():
        groups = sorted(groups)
        rng.shuffle(groups)
        n = len(groups)
        n_train = int(round(n * fracs[0]))
        n_val = int(round(n * fracs[1]))
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        cuts = {
            "train": groups[:n_train],
            "val": groups[n_train : n_train + n_val],
            "test": groups[n_train + n_val :],
        }
        for name, members in cuts.items():
            for group in members:
                split_of[group] = name
    return split_of


def extract_images(raw_dir: Path) -> Path:
    destination = raw_dir / "images"
    if any(destination.rglob("*.jpg")) or any(destination.rglob("*.jpeg")) or any(destination.rglob("*.png")):
        return destination
    archive = raw_dir / "grains.zip"
    if not archive.exists():
        raise FileNotFoundError(archive)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(destination)
    return destination


def index_images(image_root: Path) -> dict[str, Path]:
    found = {}
    for path in image_root.rglob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            found[path.name] = path
    return found


def build_examples(raw_dir: Path, split_of: dict[int, str] | None = None) -> list[dict]:
    rows = load_metadata(metadata_path(raw_dir))
    if split_of is None:
        split_of = assign_splits(rows)
    paths = index_images(extract_images(raw_dir))
    examples = []
    for row in rows:
        path = paths.get(row["image"])
        if path is None:
            examples.append({**row, "split": split_of[row["group"]], "status": "missing_file"})
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            examples.append({**row, "split": split_of[row["group"]], "status": "unreadable", "path": str(path)})
            continue
        prepared, _scale = prepare(image)
        instances = segment_beans(prepared)
        record = {
            **row,
            "split": split_of[row["group"]],
            "path": str(path),
            "status": "ok" if instances else "no_segment",
            "n_instances": len(instances),
        }
        if instances:
            chosen = max(instances, key=lambda item: item["area"])
            record["features"] = chosen["features"]
            record["chip"] = chosen["chip"]
            record["bbox"] = chosen["bbox"]
            record["area"] = chosen["area"]
        examples.append(record)
    return examples


def _sprite_from_path(path: str) -> tuple[np.ndarray, np.ndarray] | None:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    prepared, _scale = prepare(image)
    instances = segment_beans(prepared)
    if not instances:
        return None
    chosen = max(instances, key=lambda item: item["area"])
    mask = chosen["mask"]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    sprite = prepared[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    sprite_mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return sprite, sprite_mask


def compose_scenes(examples: list[dict], *, split: str = "test", n_scenes: int = 30, seed: int = 7) -> list[dict]:
    """Paste segmented beans from one split onto a plain tray.

    Layouts are synthetic. Bean pixels come from the named split only, so a
    test scene does not contain a train bean. Detection metrics on these
    scenes are not field-photo metrics.
    """
    pool = [item for item in examples if item.get("split") == split and item.get("target") and item.get("status") == "ok"]
    if len(pool) < 4:
        return []
    rng = np.random.default_rng(seed)
    scenes = []
    for scene_index in range(n_scenes):
        size = 480
        canvas = np.full((size, size, 3), (226, 223, 216), np.uint8)
        gt_mask = np.zeros((size, size), np.uint16)
        beans = []
        occupied = np.zeros((size, size), np.uint8)
        picks = rng.choice(len(pool), size=min(8, len(pool)), replace=False)
        bean_id = 1
        for pick in picks:
            source = pool[int(pick)]
            loaded = _sprite_from_path(source["path"])
            if loaded is None:
                continue
            sprite, sprite_mask = loaded
            scale = float(rng.uniform(0.45, 0.7))
            new_w = max(12, int(sprite.shape[1] * scale))
            new_h = max(12, int(sprite.shape[0] * scale))
            sprite = cv2.resize(sprite, (new_w, new_h), interpolation=cv2.INTER_AREA)
            sprite_mask = cv2.resize(sprite_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            placed = False
            for _ in range(40):
                y = int(rng.integers(2, max(3, size - new_h - 2)))
                x = int(rng.integers(2, max(3, size - new_w - 2)))
                region = occupied[y : y + new_h, x : x + new_w]
                if region.shape != sprite_mask.shape or np.any(region[sprite_mask > 0]):
                    continue
                target = canvas[y : y + new_h, x : x + new_w]
                target[sprite_mask > 0] = sprite[sprite_mask > 0]
                gt_region = gt_mask[y : y + new_h, x : x + new_w]
                gt_region[sprite_mask > 0] = bean_id
                occupied[y : y + new_h, x : x + new_w][sprite_mask > 0] = 1
                yy, xx = np.where(sprite_mask > 0)
                beans.append(
                    {
                        "id": bean_id,
                        "label": source["target"],
                        "source_name": source["source_name"],
                        "group": source["group"],
                        "bbox": (
                            int(x + xx.min()),
                            int(y + yy.min()),
                            int(xx.max() - xx.min() + 1),
                            int(yy.max() - yy.min() + 1),
                        ),
                        "composite": True,
                    }
                )
                bean_id += 1
                placed = True
                break
            if not placed:
                continue
        scenes.append(
            {
                "image_id": f"composite-{split}-{scene_index:03d}",
                "image": canvas,
                "gt_index": gt_mask,
                "beans": beans,
                "composite": True,
                "synthetic_layout": True,
                "split": split,
            }
        )
    return scenes
