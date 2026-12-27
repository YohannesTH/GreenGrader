"""Run segmentation and one classifier, then summarize the photo.

Classifiers are loaded one at a time. The language model is not loaded here.
"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np

from greengrader.grade import indicative_screen
from greengrader.labels import CLASSES
from greengrader.paths import models_dir
from greengrader.stats import summarize_labels
from greengrader.vision import draw_instances, prepare, rule_scores, segment_beans

_ONNX = {}
_CLASSICAL = None


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def available_classifiers() -> dict[str, bool]:
    root = models_dir()
    return {
        "rules": True,
        "classical": (root / "classical.joblib").exists(),
        "cnn_fp32": (root / "bean_cnn.onnx").exists(),
        "cnn_int8": (root / "bean_cnn_int8.onnx").exists(),
    }


def _onnx_session(path: Path):
    key = str(path)
    if key not in _ONNX:
        import onnxruntime as ort

        _ONNX[key] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return _ONNX[key]


def scores_for(instance: dict, classifier: str) -> tuple[str, float, dict[str, float]]:
    if classifier == "rules":
        scores = rule_scores(instance["features"])
        label = max(scores, key=scores.get)
        return label, float(scores[label]), scores
    if classifier == "classical":
        global _CLASSICAL
        from greengrader.models import load_classical, predict_classical

        if _CLASSICAL is None:
            _CLASSICAL = load_classical(models_dir() / "classical.joblib")
        return predict_classical(_CLASSICAL, instance["features"])
    filename = "bean_cnn_int8.onnx" if classifier == "cnn_int8" else "bean_cnn.onnx"
    from greengrader.vision import chip_tensor

    session = _onnx_session(models_dir() / filename)
    tensor = chip_tensor(instance["chip"])[None, ...]
    logits = session.run(["logits"], {"image": tensor})[0]
    probabilities = _softmax(logits)[0]
    scores = {name: float(probabilities[index]) for index, name in enumerate(CLASSES)}
    label = max(scores, key=scores.get)
    return label, scores[label], scores


def resolve_classifier(name: str) -> str:
    if name != "auto":
        return name
    present = available_classifiers()
    for candidate in ("cnn_int8", "cnn_fp32", "classical", "rules"):
        if present.get(candidate):
            return candidate
    return "rules"


def grade_image(
    image_bgr: np.ndarray,
    *,
    classifier: str = "auto",
    process: str = "washed",
    treat_as_graded_sample: bool = False,
    cluster_id: str = "photo-0",
) -> dict:
    chosen = resolve_classifier(classifier)
    prepared, scale = prepare(image_bgr)
    instances = segment_beans(prepared)
    labeled = []
    areas = {name: 0.0 for name in CLASSES}
    for instance in instances:
        label, score, scores = scores_for(instance, chosen)
        areas[label] += float(instance["area"])
        labeled.append(
            {
                "bbox": instance["bbox"],
                "area_px": int(instance["area"]),
                "label": label,
                "score": score,
                "scores": scores,
            }
        )
    labels = [item["label"] for item in labeled]
    clusters = [cluster_id] * len(labels)
    summary = summarize_labels(labels, clusters)
    screen = indicative_screen(
        summary["counts"],
        areas,
        process=process,
        treat_as_graded_sample=treat_as_graded_sample,
    )
    annotated = draw_instances(prepared, labeled)
    ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    card = _model_card()
    return {
        "classifier": chosen,
        "scale_from_original": scale,
        "n_beans": len(labeled),
        "beans": [
            {
                "bbox_xywh": list(item["bbox"]),
                "area_px": item["area_px"],
                "label": item["label"],
                "score": item["score"],
                "scores": item["scores"],
            }
            for item in labeled
        ],
        "counts": summary["counts"],
        "percentages_and_intervals": summary,
        "indicative_screen": screen,
        "model_card": card,
        "annotated_jpg_base64": base64.b64encode(encoded.tobytes()).decode("ascii") if ok else "",
        "report": deterministic_report(summary, screen, card, chosen),
    }


def _model_card() -> dict:
    path = models_dir() / "metadata.json"
    if not path.exists():
        return {
            "trained": False,
            "note": "No trained weights in models/. The request is using fixed color and shape rules, or weights were not recorded.",
        }
    import json

    return json.loads(path.read_text())


def deterministic_report(summary: dict, screen: dict, card: dict, classifier: str) -> str:
    n = summary["n_beans"]
    counts = summary["counts"]
    parts = [
        f"This photo shows {n} segmented bean candidates classified by {classifier}.",
        "Counts: "
        + ", ".join(f"{name} {counts[name]}" for name in CLASSES)
        + ".",
    ]
    if n:
        for name in CLASSES:
            wilson = summary["per_class"][name]["wilson"]
            if wilson["p"] is None:
                continue
            parts.append(
                f"{name} is {100 * wilson['p']:.1f}% of segmented beans "
                f"(Wilson {100 * wilson['low']:.1f}–{100 * wilson['high']:.1f}%, bean-level)."
            )
    parts.append(
        "Those intervals assume independent beans and correct labels. Beans from this single photo are one cluster, so the interval is not a lot-level confidence interval."
    )
    parts.append("This is not an official ECX or ECTA grade. Cup quality, moisture, and screen size were not measured.")
    if card.get("dataset") == "synthetic":
        parts.append("The classifier weights were fit on synthetic painted beans.")
    elif card.get("dataset") == "unicamp":
        parts.append(
            "The classifier weights were fit on the UNICAMP single-bean images (CC BY-NC 4.0), not on a photograph of an Ethiopian lot."
        )
    else:
        parts.append("Fixed color and shape rules produced these labels. They have not been calibrated on a held-out lot.")
    if screen["partial_defect_points"] is None:
        parts.append("No 2010 defect points were assigned, because this photo was not marked as the grading sample.")
    return " ".join(parts)
