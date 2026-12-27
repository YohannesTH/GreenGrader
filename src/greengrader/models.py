"""Classical logistic baseline, a small CNN, and ONNX INT8 export.

Torch and the ONNX exporter are imported only inside training functions so the
API process does not load them.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from greengrader.labels import CLASSES
from greengrader.vision import FEATURE_NAMES, feature_vector


def train_classical(features: list[dict], labels: list[str]) -> Pipeline:
    matrix = np.stack([feature_vector(item) for item in features])
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=600,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(matrix, np.array(labels))
    model.feature_names_ = list(FEATURE_NAMES)
    model.class_names_ = list(CLASSES)
    return model


def save_classical(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_classical(path: Path):
    return joblib.load(path)


def predict_classical(model, features: dict) -> tuple[str, float, dict[str, float]]:
    vector = feature_vector(features).reshape(1, -1)
    probabilities = model.predict_proba(vector)[0]
    names = [str(name) for name in model.named_steps["clf"].classes_]
    scores = {name: float(prob) for name, prob in zip(names, probabilities)}
    for name in CLASSES:
        scores.setdefault(name, 0.0)
    label = max(scores, key=scores.get)
    return label, scores[label], scores


def build_cnn(n_classes: int = 4):
    import torch
    from torch import nn

    class TinyBeanCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 64 -> 32 -> 16 -> 8. The last map stays spatial so a bite or a
            # hole is not averaged away before the linear layer.
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
            self.fc = nn.Linear(32 * 8 * 8, n_classes)

        def forward(self, batch):
            hidden = self.net(batch).flatten(1)
            return self.fc(hidden)

    return TinyBeanCNN()


def _torch_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_cnn(
    chips: list[np.ndarray],
    labels: list[str],
    val_chips: list[np.ndarray],
    val_labels: list[str],
    *,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 2026,
) -> dict:
    """Minimize cross-entropy. Chips are 64x64 BGR uint8."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from greengrader.labels import CLASS_TO_INDEX
    from greengrader.vision import chip_tensor

    torch.manual_seed(seed)
    device = _torch_device()
    model = build_cnn().to(device)
    x_train = torch.from_numpy(np.stack([chip_tensor(chip) for chip in chips]))
    y_train = torch.tensor([CLASS_TO_INDEX[label] for label in labels], dtype=torch.long)
    x_val = torch.from_numpy(np.stack([chip_tensor(chip) for chip in val_chips]))
    y_val = torch.tensor([CLASS_TO_INDEX[label] for label in val_labels], dtype=torch.long)
    counts = np.bincount(y_train.numpy(), minlength=len(CLASSES)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    history = []
    best_state = None
    best_loss = float("inf")
    stale = 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        seen = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch_y)
            seen += len(batch_y)
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val.to(device)), y_val.to(device))
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), "val_loss": float(val_loss.item()), "device": str(device)}
        history.append(row)
        if row["val_loss"] < best_loss - 1e-4:
            best_loss = row["val_loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.cpu().eval()
    return {"model": model, "history": history, "device": str(device), "best_val_loss": best_loss}


def predict_cnn(model, chips: list[np.ndarray]) -> np.ndarray:
    import torch

    from greengrader.vision import chip_tensor

    if not chips:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    batch = torch.from_numpy(np.stack([chip_tensor(chip) for chip in chips]))
    model.eval()
    with torch.no_grad():
        logits = model(batch).numpy()
    return logits


def export_onnx(model, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, 3, 64, 64, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


class _ChipReader:
    def __init__(self, chips: list[np.ndarray]) -> None:
        from greengrader.vision import chip_tensor

        self._items = [chip_tensor(chip)[None, ...] for chip in chips]
        self._index = 0

    def get_next(self):
        if self._index >= len(self._items):
            return None
        item = {"image": self._items[self._index]}
        self._index += 1
        return item

    def rewind(self) -> None:
        self._index = 0


def _argmax_agreement(left: Path, right: Path, chips: list[np.ndarray]) -> float:
    import onnxruntime as ort

    from greengrader.vision import chip_tensor

    if not chips:
        return 0.0
    session_left = ort.InferenceSession(str(left), providers=["CPUExecutionProvider"])
    session_right = ort.InferenceSession(str(right), providers=["CPUExecutionProvider"])
    same = 0
    for chip in chips:
        tensor = chip_tensor(chip)[None, ...]
        left_label = int(np.argmax(session_left.run(["logits"], {"image": tensor})[0]))
        right_label = int(np.argmax(session_right.run(["logits"], {"image": tensor})[0]))
        same += left_label == right_label
    return same / len(chips)


def export_int8(fp32_path: Path, int8_path: Path, calibration_chips: list[np.ndarray]) -> str:
    """Write INT8 and keep the variant whose labels stay closest to FP32.

    Static QDQ is tried first. On this small net it can move the argmax even
    when calibration succeeds, so dynamic weight-only INT8 replaces it when
    the two disagree on the calibration chips. The returned string is the
    method that was kept.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_path = int8_path.with_name(int8_path.stem + "_dynamic.onnx")
    quantize_dynamic(str(fp32_path), str(dynamic_path), weight_type=QuantType.QInt8)
    probe = calibration_chips[:64]
    dynamic_agreement = _argmax_agreement(fp32_path, dynamic_path, probe)
    static_error = None
    static_agreement = -1.0
    static_path = int8_path.with_name(int8_path.stem + "_static.onnx")
    try:
        from onnxruntime.quantization import CalibrationMethod, QuantFormat, quantize_static

        quantize_static(
            model_input=str(fp32_path),
            model_output=str(static_path),
            calibration_data_reader=_ChipReader(probe),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            per_channel=True,
        )
        static_agreement = _argmax_agreement(fp32_path, static_path, probe)
    except Exception as exc:
        static_error = f"{type(exc).__name__}: {exc}"

    if static_agreement > dynamic_agreement and static_path.exists():
        static_path.replace(int8_path)
        dynamic_path.unlink(missing_ok=True)
        return f"static_qdq_int8 agreement={static_agreement:.3f}"

    dynamic_path.replace(int8_path)
    static_path.unlink(missing_ok=True)
    reason = f"dynamic_weight_int8 agreement={dynamic_agreement:.3f}"
    if static_error:
        reason += f"; static_failed ({static_error})"
    elif static_agreement >= 0:
        reason += f"; static_qdq_agreement={static_agreement:.3f}"
    return reason
