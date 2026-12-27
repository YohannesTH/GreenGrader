"""Train the local vision models and write measured results.

Default data is painted beans. UNICAMP crops are used only when grains.zip has
been extracted, and those metrics are stored under a separate key. Synthetic
images are never added to the UNICAMP split.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from greengrader.labels import CLASSES
from greengrader.metrics import classification_report, mask_iou, mean_average_precision
from greengrader.models import export_int8, export_onnx, save_classical, train_classical, train_cnn
from greengrader.paths import models_dir, repo_root, results_dir
from greengrader.synth import contact_sheet, isolated_bean, render_scene
from greengrader.vision import segment_beans


def _collect(n_per_class: int, seed0: int) -> tuple[list[dict], list[np.ndarray], list[str]]:
    features: list[dict] = []
    chips: list[np.ndarray] = []
    labels: list[str] = []
    seed = seed0
    for label in CLASSES:
        got = 0
        while got < n_per_class:
            scene = isolated_bean(seed, label)
            seed += 1
            found = segment_beans(scene["image"])
            if not found:
                continue
            chosen = max(found, key=lambda item: item["area"])
            features.append(chosen["features"])
            chips.append(chosen["chip"])
            labels.append(label)
            got += 1
    return features, chips, labels


def _scene_detection(n_scenes: int, seed0: int, scorer) -> dict:
    detections = {name: [] for name in CLASSES}
    ground_truth = {name: [] for name in CLASSES}
    ious = []
    for index in range(n_scenes):
        scene = render_scene(seed0 + index, n_beans=8)
        image_id = f"synthetic-{seed0 + index}"
        for bean in scene["beans"]:
            ground_truth[bean["label"]].append({"image_id": image_id, "box": bean["bbox"]})
        instances = segment_beans(scene["image"])
        gt = scene["gt_index"]
        for instance in instances:
            label, score, _scores = scorer(instance)
            detections[label].append(
                {"image_id": image_id, "box": instance["bbox"], "score": float(score)}
            )
            ys, xs = np.where(instance["mask"] > 0)
            if len(xs) == 0:
                continue
            cy, cx = int(ys.mean()), int(xs.mean())
            gt_id = int(gt[min(cy, gt.shape[0] - 1), min(cx, gt.shape[1] - 1)])
            if gt_id == 0:
                continue
            ious.append(mask_iou(instance["mask"] > 0, gt == gt_id))
    ap = mean_average_precision(detections, ground_truth, 0.5)
    return {
        "data": "synthetic_painted_geometry",
        "n_scenes": n_scenes,
        "mean_mask_iou_on_hits": float(np.mean(ious)) if ious else None,
        "n_iou_pairs": len(ious),
        "map50": ap,
    }


def _rss_mb() -> float | None:
    try:
        import resource
        import sys

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes. Linux reports kilobytes.
        if sys.platform == "darwin":
            return rss / (1024 * 1024)
        return rss / 1024
    except Exception:
        return None


def train_and_evaluate(*, epochs: int = 16, per_class: int = 64) -> dict:
    from greengrader.infer import grade_image
    from greengrader.models import load_classical, predict_classical
    from greengrader.vision import rule_scores

    train_f, train_c, train_y = _collect(per_class, 10_000)
    val_f, val_c, val_y = _collect(max(8, per_class // 4), 40_000)
    test_f, test_c, test_y = _collect(max(12, per_class // 3), 70_000)

    classical = train_classical(train_f, train_y)
    classical_path = models_dir() / "classical.joblib"
    save_classical(classical, classical_path)

    cnn = train_cnn(train_c, train_y, val_c, val_y, epochs=epochs, batch_size=32)
    history = cnn["history"]
    fp32 = models_dir() / "bean_cnn.onnx"
    int8 = models_dir() / "bean_cnn_int8.onnx"
    export_onnx(cnn["model"], fp32)
    quant_method = export_int8(fp32, int8, val_c)
    del cnn

    def pred_rules(features):
        scores = rule_scores(features)
        label = max(scores, key=scores.get)
        return label

    model = load_classical(classical_path)
    reports = {
        "rules": classification_report(test_y, [pred_rules(item) for item in test_f], CLASSES),
        "classical": classification_report(
            test_y,
            [predict_classical(model, item)[0] for item in test_f],
            CLASSES,
        ),
    }
    import onnxruntime as ort

    session_fp32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    session_int8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])

    def pred_onnx(session, chips):
        from greengrader.vision import chip_tensor

        labels = []
        for chip in chips:
            tensor = chip_tensor(chip)[None, ...]
            logits = session.run(["logits"], {"image": tensor})[0]
            labels.append(CLASSES[int(np.argmax(logits))])
        return labels

    reports["cnn_fp32"] = classification_report(test_y, pred_onnx(session_fp32, test_c), CLASSES)
    reports["cnn_int8"] = classification_report(test_y, pred_onnx(session_int8, test_c), CLASSES)

    def score_rules(instance):
        scores = rule_scores(instance["features"])
        label = max(scores, key=scores.get)
        return label, scores[label], scores

    detection = _scene_detection(12, 9000, score_rules)

    timings = []
    for seed in range(5):
        image = render_scene(seed, n_beans=10)["image"]
        start = time.perf_counter()
        grade_image(image, classifier="cnn_int8")
        timings.append(time.perf_counter() - start)
    # Drop the first call, which includes session startup.
    steady = timings[1:] or timings

    sheet = contact_sheet([render_scene(seed, n_beans=6) for seed in range(8)])
    review = results_dir() / "synthetic_review_sheet.jpg"
    cv2.imwrite(str(review), sheet)

    card = {
        "trained": True,
        "dataset": "synthetic",
        "note": (
            "Weights were fit on painted beans from greengrader.synth. "
            "They are not a measurement of the UNICAMP photos or of an Ethiopian lot. "
            f"Review sheet: {review.name}."
        ),
        "classes": list(CLASSES),
        "cnn_train_device": history[-1]["device"] if history else None,
        "quantization": quant_method,
        "unicamp_image_training": "not_yet_run",
    }
    (models_dir() / "metadata.json").write_text(json.dumps(card, indent=2))
    report = {
        "dataset": "synthetic_painted_geometry",
        "warning": "These numbers measure the painted generator. They are not field accuracy.",
        "n_train": len(train_y),
        "n_val": len(val_y),
        "n_test": len(test_y),
        "cnn_history": history,
        "quantization": quant_method,
        "classification": {
            name: {"accuracy": item["accuracy"], "per_class": item["per_class"]}
            for name, item in reports.items()
        },
        "segmentation_and_rules": detection,
        "cpu_benchmark": {
            "status": "ran",
            "device": "cpu",
            "classifier": "cnn_int8",
            "n_timed_images": len(steady),
            "latency_seconds_mean": float(np.mean(steady)),
            "latency_seconds_max": float(np.max(steady)),
            "process_max_rss_mb": _rss_mb(),
            "onnx_fp32_bytes": fp32.stat().st_size,
            "onnx_int8_bytes": int8.stat().st_size,
            "classical_bytes": classical_path.stat().st_size,
        },
        "gpu_benchmark": {
            "status": "not_yet_run",
            "reason": "ONNX inference in this run used CPUExecutionProvider. No separate GPU timing was recorded.",
        },
        "review_sheet": str(review),
    }
    path = results_dir() / "vision_eval.json"
    path.write_text(json.dumps(report, indent=2))
    (results_dir() / "benchmark_cpu.json").write_text(json.dumps(report["cpu_benchmark"], indent=2))
    print(json.dumps({"wrote": str(path), "accuracy": {k: v["accuracy"] for k, v in report["classification"].items()}}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--per-class", type=int, default=64)
    args = parser.parse_args()
    train_and_evaluate(epochs=args.epochs, per_class=args.per_class)
    print(repo_root())


if __name__ == "__main__":
    main()
