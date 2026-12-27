"""Synthetic tray photos.

Every image from this module is painted geometry, not a photograph of coffee.
The generator exists so the segmentation code can be tested without a dataset
and so a person can see the visual rules before trusting them. Do not mix these
images into the UNICAMP train or test split.
"""

from __future__ import annotations

import math

import numpy as np
import cv2

from greengrader.labels import CLASSES


def _draw_bean(rng: np.random.Generator, label: str) -> tuple[np.ndarray, np.ndarray]:
    side = 96
    mask = np.zeros((side, side), np.uint8)
    color = np.zeros((side, side, 3), np.uint8)
    center = (side // 2 + int(rng.integers(-3, 4)), side // 2 + int(rng.integers(-3, 4)))
    axes = (int(rng.integers(28, 38)), int(rng.integers(16, 24)))
    angle = float(rng.uniform(0, 180))
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, thickness=-1)
    if label == "black":
        base = np.array([18, 18, 20], dtype=np.int16)
    elif label == "broken":
        base = np.array([55, 100, 75], dtype=np.int16)
    else:
        base = np.array([50, 105, 78], dtype=np.int16)
    noise = rng.normal(0, 6, size=(side, side, 3))
    painted = np.clip(base + noise, 0, 255).astype(np.uint8)
    color[mask > 0] = painted[mask > 0]
    if label == "broken":
        # Bite the rim along the major axis. An axis-aligned cut misses a
        # rotated ellipse and leaves a nearly convex outline.
        theta = math.radians(angle)
        bite = (
            int(round(center[0] + axes[0] * math.cos(theta))),
            int(round(center[1] + axes[0] * math.sin(theta))),
        )
        radius = max(14, min(axes) // 2 + 8)
        cv2.circle(mask, bite, radius, 0, thickness=-1)
        color[mask == 0] = 0
    if label == "insect":
        for _ in range(int(rng.integers(1, 3))):
            radius = int(rng.integers(5, 8))
            for _try in range(12):
                pt = (int(rng.integers(28, 68)), int(rng.integers(28, 68)))
                if mask[pt[1], pt[0]] > 0:
                    cv2.circle(color, pt, radius, (8, 8, 8), thickness=-1)
                    break
    yy, xx = np.where(mask > 0)
    if len(xx) == 0:
        mask = np.zeros((side, side), np.uint8)
        cv2.ellipse(mask, (48, 48), (30, 18), 0, 0, 360, 255, thickness=-1)
        color[mask > 0] = (50, 105, 78)
        yy, xx = np.where(mask > 0)
    y0, y1, x0, x1 = yy.min(), yy.max(), xx.min(), xx.max()
    return color[y0 : y1 + 1, x0 : x1 + 1], mask[y0 : y1 + 1, x0 : x1 + 1]


def render_scene(
    seed: int,
    *,
    n_beans: int = 12,
    size: int = 480,
    class_probs: tuple[float, float, float, float] = (0.5, 0.2, 0.15, 0.15),
) -> dict:
    """Paint one tray. Returned masks are ground truth, not model output."""
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (232, 228, 220), np.uint8)
    paper = rng.normal(0, 2, size=(size, size, 3))
    canvas = np.clip(canvas.astype(np.float32) + paper, 0, 255).astype(np.uint8)
    gt = np.zeros((size, size), np.uint16)
    beans = []
    occupied = np.zeros((size, size), np.uint8)
    for index in range(1, n_beans + 1):
        label = str(rng.choice(list(CLASSES), p=list(class_probs)))
        sprite, sprite_mask = _draw_bean(rng, label)
        placed = False
        for _ in range(50):
            y = int(rng.integers(4, size - sprite.shape[0] - 4))
            x = int(rng.integers(4, size - sprite.shape[1] - 4))
            region = occupied[y : y + sprite.shape[0], x : x + sprite.shape[1]]
            if np.any(region[sprite_mask > 0]):
                continue
            target = canvas[y : y + sprite.shape[0], x : x + sprite.shape[1]]
            target[sprite_mask > 0] = sprite[sprite_mask > 0]
            gt_region = gt[y : y + sprite.shape[0], x : x + sprite.shape[1]]
            gt_region[sprite_mask > 0] = index
            occupied[y : y + sprite.shape[0], x : x + sprite.shape[1]][sprite_mask > 0] = 1
            ys, xs = np.where(sprite_mask > 0)
            beans.append(
                {
                    "id": index,
                    "label": label,
                    "bbox": (int(x + xs.min()), int(y + ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)),
                    "synthetic": True,
                }
            )
            placed = True
            break
        if not placed:
            continue
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    return {"image": canvas, "gt_index": gt, "beans": beans, "synthetic": True, "seed": seed}


def isolated_bean(seed: int, label: str) -> dict:
    """One painted bean on a plain background. The pixels are not a photograph."""
    rng = np.random.default_rng(seed)
    sprite, sprite_mask = _draw_bean(rng, label)
    size = 220
    canvas = np.full((size, size, 3), (232, 228, 220), np.uint8)
    y = max(0, (size - sprite.shape[0]) // 2)
    x = max(0, (size - sprite.shape[1]) // 2)
    y1, x1 = min(size, y + sprite.shape[0]), min(size, x + sprite.shape[1])
    sprite = sprite[: y1 - y, : x1 - x]
    sprite_mask = sprite_mask[: y1 - y, : x1 - x]
    target = canvas[y:y1, x:x1]
    target[sprite_mask > 0] = sprite[sprite_mask > 0]
    return {"image": canvas, "label": label, "synthetic": True, "seed": seed}


def contact_sheet(scenes: list[dict], columns: int = 4) -> np.ndarray:
    thumbs = []
    for scene in scenes:
        thumb = cv2.resize(scene["image"], (240, 240), interpolation=cv2.INTER_AREA)
        cv2.putText(
            thumb,
            f"SYNTHETIC seed {scene['seed']}",
            (8, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        thumbs.append(thumb)
    if not thumbs:
        return np.zeros((32, 32, 3), np.uint8)
    while len(thumbs) % columns:
        thumbs.append(np.full_like(thumbs[0], 245))
    rows = [np.concatenate(thumbs[i : i + columns], axis=1) for i in range(0, len(thumbs), columns)]
    return np.concatenate(rows, axis=0)
