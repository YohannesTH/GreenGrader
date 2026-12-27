"""Train and evaluate classical, rules, and CNN models on UNICAMP crops.

Keeps UNICAMP artifacts and metrics separate from synthetic painted geometry.
Writes models to models/unicamp/ and evaluation JSON to
results/unicamp_vision_eval.json.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from greengrader.data import RAW_DIR_NAME, assign_splits, build_examples, compose_scenes, load_metadata, metadata_path
from greengrader.labels import CLASSES
from greengrader.metrics import classification_report, mask_iou, mean_average_precision
from greengrader.models import export_int8, export_onnx, load_classical, predict_classical, save_classical, train_classical, train_cnn
from greengrader.paths import models_dir, repo_root, results_dir
from greengrader.vision import chip_tensor, rule_scores, segment_beans


def _check_no_group_leakage(examples: list[dict]) -> None:
    seen: dict[int, set[str]] = {}
    for row in examples:
        seen.setdefault(int(row["group"]), set()).add(row["split"])
    leaked = {g: sorted(s) for g, s in seen.items() if len(s) > 1}
    if leaked:
        raise RuntimeError(f"Group leakage across splits: {leaked}")


def _eval_composites(scenes: list[dict], scorer) -> dict:
    if not scenes:
        return {"status": "not_yet_run", "reason": "Insufficient test sprites for composite scenes."}
    detections = {name: [] for name in CLASSES}
    ground_truth = {name: [] for name in CLASSES}
    ious = []
    for scene in scenes:
        image_id = scene["image_id"]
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
    return {
        "data": "unicamp_test_composites_synthetic_layout",
        "warning": "Bean pixels are from held-out UNICAMP test split only; tray layout is synthetic.",
        "n_scenes": len(scenes),
        "mean_mask_iou_on_hits": float(np.mean(ious)) if ious else None,
        "n_iou_pairs": len(ious),
        "map50": mean_average_precision(detections, ground_truth, 0.5),
    }


def _benchmark_onnx(onnx_path: Path, chips: list[np.ndarray], provider: str = "CPUExecutionProvider") -> dict:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if provider not in available:
        return {"status": "not_yet_run", "reason": f"{provider} not available (have: {available})"}
    if not chips:
        return {"status": "not_yet_run", "reason": "No chips available for timing."}
    session = ort.InferenceSession(str(onnx_path), providers=[provider])
    tensors = [chip_tensor(chip)[None, ...] for chip in chips[:64]]
    # Warm up once
    session.run(["logits"], {"image": tensors[0]})
    times = []
    for tensor in tensors:
        t0 = time.perf_counter()
        session.run(["logits"], {"image": tensor})
        times.append(time.perf_counter() - t0)
    return {
        "status": "ran",
        "provider": provider,
        "model": onnx_path.name,
        "n_chips": len(tensors),
        "chip_latency_ms_mean": float(np.mean(times) * 1000.0),
        "chip_latency_ms_max": float(np.max(times) * 1000.0),
        "bytes": onnx_path.stat().st_size,
    }


def run_unicamp(
    *,
    raw_dir: Path | None = None,
    out_models: Path | None = None,
    out_eval: Path | None = None,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 2e-3,
    n_composites: int = 24,
) -> dict:
    raw = raw_dir or (repo_root() / RAW_DIR_NAME)
    target_models = out_models or (models_dir() / "unicamp")
    target_models.mkdir(parents=True, exist_ok=True)
    eval_path = out_eval or (results_dir() / "unicamp_vision_eval.json")

    rows = load_metadata(metadata_path(raw))
    split_of = assign_splits(rows)
    all_examples = build_examples(raw, split_of)
    _check_no_group_leakage(all_examples)

    status_counts = dict(Counter(item["status"] for item in all_examples))
    in_scope = [item for item in all_examples if item.get("target") and item["status"] == "ok"]
    train = [item for item in in_scope if item["split"] == "train"]
    val = [item for item in in_scope if item["split"] == "val"]
    test = [item for item in in_scope if item["split"] == "test"]

    if not train or not val or not test:
        raise RuntimeError(f"Empty split after filtering: train={len(train)}, val={len(val)}, test={len(test)}")

    classical = train_classical([x["features"] for x in train], [x["target"] for x in train])
    classical_path = target_models / "classical.joblib"
    save_classical(classical, classical_path)

    cnn = train_cnn(
        [x["chip"] for x in train],
        [x["target"] for x in train],
        [x["chip"] for x in val],
        [x["target"] for x in val],
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )
    history = cnn["history"]
    fp32_path = target_models / "bean_cnn.onnx"
    int8_path = target_models / "bean_cnn_int8.onnx"
    export_onnx(cnn["model"], fp32_path)
    quant_method = export_int8(fp32_path, int8_path, [x["chip"] for x in val])
    del cnn

    loaded_classical = load_classical(classical_path)
    test_y = [x["target"] for x in test]
    test_features = [x["features"] for x in test]
    test_chips = [x["chip"] for x in test]

    def pred_rules(feat):
        scores = rule_scores(feat)
        return max(scores, key=scores.get)

    import onnxruntime as ort

    s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    s_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    def pred_onnx(session, chips):
        preds = []
        for chip in chips:
            tensor = chip_tensor(chip)[None, ...]
            logits = session.run(["logits"], {"image": tensor})[0]
            preds.append(CLASSES[int(np.argmax(logits))])
        return preds

    fp32_preds = pred_onnx(s_fp32, test_chips)
    int8_preds = pred_onnx(s_int8, test_chips)
    test_fp32_int8_agreement = float(np.mean([a == b for a, b in zip(fp32_preds, int8_preds)]))

    reports = {
        "rules": classification_report(test_y, [pred_rules(f) for f in test_features], CLASSES),
        "classical": classification_report(test_y, [predict_classical(loaded_classical, f)[0] for f in test_features], CLASSES),
        "cnn_fp32": classification_report(test_y, fp32_preds, CLASSES),
        "cnn_int8": classification_report(test_y, int8_preds, CLASSES),
    }

    # Evaluate composite tray scenes made strictly from held-out test beans
    composites = compose_scenes(all_examples, split="test", n_scenes=n_composites, seed=7)

    def score_cnn_int8(instance):
        tensor = chip_tensor(instance["chip"])[None, ...]
        logits = s_int8.run(["logits"], {"image": tensor})[0][0]
        shifted = logits - logits.max()
        probs = np.exp(shifted)
        probs = probs / probs.sum()
        scores = {name: float(probs[i]) for i, name in enumerate(CLASSES)}
        label = max(scores, key=scores.get)
        return label, scores[label], scores

    composite_eval = _eval_composites(composites, score_cnn_int8)

    # Save a small contact sheet of composite test scenes (never synthetic paint)
    sheet_path = results_dir() / "unicamp_composite_review_sheet.jpg"
    if composites:
        thumbs = []
        for scene in composites[:8]:
            thumb = cv2.resize(scene["image"], (240, 240), interpolation=cv2.INTER_AREA)
            cv2.putText(thumb, scene["image_id"], (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
            thumbs.append(thumb)
        while len(thumbs) % 4:
            thumbs.append(np.full_like(thumbs[0], 245))
        grid = np.concatenate(
            [np.concatenate(thumbs[i : i + 4], axis=1) for i in range(0, len(thumbs), 4)],
            axis=0,
        )
        cv2.imwrite(str(sheet_path), grid)

    card = {
        "trained": True,
        "dataset": "unicamp",
        "license": "CC BY-NC 4.0",
        "doi": "10.25824/redu/8BNEOD",
        "note": (
            "Weights were fit on UNICAMP single-bean photographs (in-scope: sound, peaberry->normal, "
            "black, broken, insect), grouped by bean id so both faces stay in one split. "
            "Synthetic painted beans were NOT used."
        ),
        "classes": list(CLASSES),
        "cnn_train_device": history[-1]["device"] if history else None,
        "quantization": quant_method,
        "unicamp_image_training": "ran",
    }
    (target_models / "metadata.json").write_text(json.dumps(card, indent=2))

    report = {
        "dataset": "unicamp",
        "doi": "10.25824/redu/8BNEOD",
        "license": "CC BY-NC 4.0",
        "warning": (
            "Single-bean lab photos mapped to 4 classes (peaberry->normal; immature/sour/shell/shell_center excluded). "
            "Not a field-photo accuracy measurement on Ethiopian coffee lots."
        ),
        "metadata_rows": len(rows),
        "status_counts": status_counts,
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "split_class_counts": {
            "train": dict(Counter(x["target"] for x in train)),
            "val": dict(Counter(x["target"] for x in val)),
            "test": dict(Counter(x["target"] for x in test)),
        },
        "source_label_counts_test": dict(Counter(x["source_name"] for x in test)),
        "cnn_history": history,
        "quantization": quant_method,
        "test_fp32_int8_agreement": test_fp32_int8_agreement,
        "classification": {
            name: {
                "accuracy": item["accuracy"],
                "per_class": item["per_class"],
                "confusion": item["confusion"],
            }
            for name, item in reports.items()
        },
        "composite_detection_cnn_int8": composite_eval,
        "cpu_chip_benchmark": _benchmark_onnx(int8_path, test_chips, "CPUExecutionProvider"),
        "gpu_chip_benchmark": _benchmark_onnx(fp32_path, test_chips, "CUDAExecutionProvider"),
        "artifacts_dir": str(target_models),
        "review_sheet": str(sheet_path) if composites else None,
    }
    eval_path.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "wrote": str(eval_path),
                "models": str(target_models),
                "n_train": len(train),
                "n_val": len(val),
                "n_test": len(test),
                "accuracy": {k: v["accuracy"] for k, v in report["classification"].items()},
                "test_fp32_int8_agreement": test_fp32_int8_agreement,
                "quantization": quant_method,
            },
            indent=2,
        )
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--n-composites", type=int, default=24)
    args = parser.parse_args()
    run_unicamp(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_composites=args.n_composites,
    )


if __name__ == "__main__":
    main()
