"""OpenCV preprocessing, classical segmentation, and hand-built features."""

from __future__ import annotations

import math

import cv2
import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "mean_b",
    "mean_g",
    "mean_r",
    "mean_v",
    "std_v",
    "mean_s",
    "dark_frac",
    "circularity",
    "solidity",
    "aspect",
    "extent",
    "hole_count",
    "hole_area_frac",
)

CLASS_COLORS = {
    "normal": (40, 130, 70),
    "broken": (30, 140, 220),
    "black": (40, 40, 40),
    "insect": (40, 40, 200),
}


def resize_max(image: np.ndarray, max_side: int = 1280) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    side = max(height, width)
    if side <= max_side:
        return image, 1.0
    scale = max_side / side
    resized = cv2.resize(image, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def correct_light(image: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel. Geometry stays put."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, green_red, blue_yellow = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    merged = cv2.merge([clahe.apply(lightness), green_red, blue_yellow])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def prepare(image: np.ndarray, max_side: int = 1280) -> tuple[np.ndarray, float]:
    scaled, scale = resize_max(image, max_side)
    return correct_light(scaled), scale


def _foreground_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    border_v = np.median(
        np.concatenate([value[0, :], value[-1, :], value[:, 0], value[:, -1]]).astype(np.float32)
    )
    border_s = np.median(
        np.concatenate(
            [saturation[0, :], saturation[-1, :], saturation[:, 0], saturation[:, -1]]
        ).astype(np.float32)
    )
    # Widen before adding. uint8 addition wraps 230+25 back to 0 and
    # paints the whole light tray as foreground.
    value_i = value.astype(np.int16)
    saturation_i = saturation.astype(np.int16)
    if border_v >= 140 and border_s <= 50:
        mask = ((value_i + 35 < border_v) | (saturation_i > border_s + 25)).astype(np.uint8) * 255
    elif border_v <= 80:
        mask = (value_i > border_v + 25).astype(np.uint8) * 255
    else:
        blur = cv2.GaussianBlur(value, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if float(mask.mean()) > 160:
        mask = cv2.bitwise_not(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=-1)
    return filled


def _split_component(color: np.ndarray, comp: np.ndarray) -> list[np.ndarray]:
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    if float(dist.max()) < 8:
        return [comp]
    # Keep only the cores. A lower cut follows the ridge of one ellipse and
    # watershed then invents extra beans.
    cores = (dist >= 0.55 * float(dist.max())).astype(np.uint8)
    peak_count, peak_markers = cv2.connectedComponents(cores)
    if peak_count <= 2:
        return [comp]
    markers = peak_markers + 1
    unknown = (comp > 0) & (cores == 0)
    markers[unknown] = 0
    markers[comp == 0] = 1
    flooded = cv2.watershed(color.copy(), markers.astype(np.int32))
    parts = []
    for label in range(2, peak_count + 1):
        part = (flooded == label).astype(np.uint8) * 255
        if int(part.sum() // 255) >= 120:
            parts.append(part)
    return parts or [comp]


def _chip(image: np.ndarray, mask: np.ndarray, out: int = 64) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    side = int(max(x1 - x0 + 1, y1 - y0 + 1) * 1.25) + 2
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    left, top = cx - side // 2, cy - side // 2
    canvas = np.full((side, side, 3), 180, np.uint8)
    src_x0, src_y0 = max(0, left), max(0, top)
    src_x1, src_y1 = min(image.shape[1], left + side), min(image.shape[0], top + side)
    dst_x0, dst_y0 = src_x0 - left, src_y0 - top
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return None
    region = image[src_y0:src_y1, src_x0:src_x1]
    region_mask = mask[src_y0:src_y1, src_x0:src_x1] > 0
    patch = canvas[dst_y0 : dst_y0 + region.shape[0], dst_x0 : dst_x0 + region.shape[1]]
    patch[region_mask] = region[region_mask]
    return cv2.resize(canvas, (out, out), interpolation=cv2.INTER_AREA)


def _features(image: np.ndarray, mask: np.ndarray, contour: np.ndarray) -> dict[str, float] | None:
    area = float(cv2.contourArea(contour))
    if area < 80:
        return None
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 0.0 if perimeter <= 1 else float(4.0 * math.pi * area / (perimeter * perimeter))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = 0.0 if hull_area <= 1 else area / hull_area
    rect = cv2.minAreaRect(contour)
    rw, rh = rect[1]
    aspect = float(max(rw, rh) / max(1.0, min(rw, rh)))
    _x, _y, bw, bh = cv2.boundingRect(contour)
    extent = area / float(max(1, bw * bh))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sel = mask > 0
    pixels = image[sel].astype(np.float64)
    value = hsv[:, :, 2][sel].astype(np.float64)
    saturation = hsv[:, :, 1][sel].astype(np.float64)
    if len(value) == 0:
        return None
    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dark = ((hsv[:, :, 2] < 45) & (eroded > 0)).astype(np.uint8)
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    hole_area = 0
    hole_count = 0
    for label in range(1, count):
        blob = int(stats[label, cv2.CC_STAT_AREA])
        if 6 <= blob <= 0.12 * area:
            hole_count += 1
            hole_area += blob
    return {
        "mean_b": float(pixels[:, 0].mean() / 255.0),
        "mean_g": float(pixels[:, 1].mean() / 255.0),
        "mean_r": float(pixels[:, 2].mean() / 255.0),
        "mean_v": float(value.mean()),
        "std_v": float(value.std()),
        "mean_s": float(saturation.mean()),
        "dark_frac": float((value < 45).mean()),
        "circularity": circularity,
        "solidity": solidity,
        "aspect": aspect,
        "extent": extent,
        "hole_count": float(hole_count),
        "hole_area_frac": float(hole_area / area),
    }


def feature_vector(features: dict[str, float]) -> np.ndarray:
    return np.array([float(features[name]) for name in FEATURE_NAMES], dtype=np.float64)


def segment_beans(image: np.ndarray, min_area: int = 150) -> list[dict]:
    """Return one dict per segmented bean candidate.

    The mask is a classical foreground proposal. It is not a learned segmenter.
    """
    mask = _fill_holes(_foreground_mask(image))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    image_area = image.shape[0] * image.shape[1]
    instances = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_area or area > 0.9 * image_area:
            continue
        comp = (labels == index).astype(np.uint8) * 255
        for part in _split_component(image, comp):
            contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            part_area = int(cv2.contourArea(contour))
            if part_area < min_area:
                continue
            filled = np.zeros_like(part)
            cv2.drawContours(filled, [contour], -1, 255, thickness=-1)
            features = _features(image, filled, contour)
            chip = _chip(image, filled)
            if features is None or chip is None:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            instances.append(
                {
                    "mask": filled,
                    "bbox": (int(x), int(y), int(w), int(h)),
                    "area": part_area,
                    "features": features,
                    "chip": chip,
                    "contour": contour,
                }
            )
    return instances


def rule_scores(features: dict[str, float]) -> dict[str, float]:
    """Fixed color and shape rules. Scores are ranks, not calibrated probabilities.

    Thresholds were chosen from the definition of the four classes (black is
    dark, insect damage is a dark spot on a lighter bean, broken beans lose
    solidity). They are not a fit to the test split.
    """
    scores = {"normal": 0.15, "broken": 0.1, "black": 0.1, "insect": 0.1}
    if features["mean_v"] < 55 or features["dark_frac"] > 0.45:
        scores["black"] = 0.9
    elif features["hole_count"] >= 1 and features["hole_area_frac"] >= 0.004 and features["mean_v"] > 60:
        scores["insect"] = 0.75
    elif features["solidity"] < 0.97 or features["circularity"] < 0.55:
        scores["broken"] = 0.7
    else:
        scores["normal"] = 0.6
    return scores


def chip_tensor(chip_bgr: np.ndarray) -> np.ndarray:
    """NCHW RGB float32 in [0, 1], 64x64."""
    rgb = cv2.cvtColor(chip_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != 64 or rgb.shape[1] != 64:
        rgb = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
    array = rgb.astype(np.float32) / 255.0
    return np.transpose(array, (2, 0, 1))


def draw_instances(image: np.ndarray, labeled: list[dict]) -> np.ndarray:
    canvas = image.copy()
    for item in labeled:
        color = CLASS_COLORS.get(item["label"], (80, 80, 80))
        x, y, w, h = item["bbox"]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        text = f"{item['label']} {item['score']:.2f}"
        cv2.putText(canvas, text, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return canvas
