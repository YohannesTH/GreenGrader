"""IoU, mask overlap, and VOC-style average precision at a single IoU threshold."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union for boxes stored as (x, y, w, h)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    left = a.astype(bool)
    right = b.astype(bool)
    inter = np.logical_and(left, right).sum()
    union = np.logical_or(left, right).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Area under the precision-recall curve with precision made non-increasing.

    This is the all-point interpolation used by Pascal VOC from 2010 onward,
    at whatever single IoU threshold the caller already applied. It is not
    COCO mAP, which averages AP from IoU 0.50 to 0.95.
    """
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def average_precision_at_iou(
    detections: list[dict],
    ground_truth: list[dict],
    iou_threshold: float = 0.5,
) -> float:
    """AP for one class.

    Each detection needs image_id, box (x, y, w, h), and score.
    Each ground-truth box needs image_id and box.
    A detection matches at most one unmatched ground-truth box of the same image.
    """
    if not ground_truth:
        return 0.0 if detections else 0.0
    if not detections:
        return 0.0
    order = sorted(detections, key=lambda item: -float(item["score"]))
    gt_ids: dict[str, list[int]] = defaultdict(list)
    for index, gt in enumerate(ground_truth):
        gt_ids[str(gt["image_id"])].append(index)
    matched: set[int] = set()
    tp: list[int] = []
    fp: list[int] = []
    for det in order:
        best = 0.0
        best_index = None
        for index in gt_ids.get(str(det["image_id"]), []):
            if index in matched:
                continue
            score = box_iou(det["box"], ground_truth[index]["box"])
            if score > best:
                best = score
                best_index = index
        if best_index is not None and best >= iou_threshold:
            matched.add(best_index)
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    recalls = tp_c / len(ground_truth)
    precisions = tp_c / np.maximum(tp_c + fp_c, 1e-12)
    return average_precision(recalls, precisions)


def mean_average_precision(
    detections_by_class: dict[str, list[dict]],
    ground_truth_by_class: dict[str, list[dict]],
    iou_threshold: float = 0.5,
) -> dict:
    """mAP over classes that have at least one ground-truth box."""
    per_class = {}
    values = []
    classes = sorted(set(detections_by_class) | set(ground_truth_by_class))
    for name in classes:
        gts = ground_truth_by_class.get(name, [])
        dets = detections_by_class.get(name, [])
        if not gts:
            per_class[name] = None
            continue
        ap = average_precision_at_iou(dets, gts, iou_threshold)
        per_class[name] = ap
        values.append(ap)
    return {
        "iou_threshold": iou_threshold,
        "per_class_ap": per_class,
        "map": float(np.mean(values)) if values else None,
        "note": "This is mean AP at one IoU threshold (AP50 when the threshold is 0.5), not COCO mAP@[.5:.95].",
    }


def classification_report(y_true: list[str], y_pred: list[str], classes: tuple[str, ...]) -> dict:
    matrix = {true: {pred: 0 for pred in classes} for true in classes}
    for truth, pred in zip(y_true, y_pred):
        if truth in matrix and pred in matrix[truth]:
            matrix[truth][pred] += 1
    per_class = {}
    correct = 0
    total = 0
    for name in classes:
        support = sum(matrix[name].values())
        tp = matrix[name][name]
        predicted = sum(matrix[true][name] for true in classes)
        correct += tp
        total += support
        precision = tp / predicted if predicted else None
        recall = tp / support if support else None
        f1 = None
        if precision is not None and recall is not None and precision + recall:
            f1 = 2 * precision * recall / (precision + recall)
        per_class[name] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "n": total,
        "accuracy": (correct / total) if total else None,
        "confusion": matrix,
        "per_class": per_class,
    }
