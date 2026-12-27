"""Lexical retrieval and scoring for the report-writing comparison.

This is bag-of-words RAG. It does not load an embedding model. Fine-tuned
weights are produced only by the QLoRA notebook; this module records them as
not yet run until a merged GGUF is present.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from greengrader.paths import knowledge_dir, models_dir


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def knowledge_chunks() -> list[dict]:
    text = (knowledge_dir() / "grading_notes.md").read_text()
    parts = re.split(r"\n(?=## )", text)
    chunks = []
    for index, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        title = part.splitlines()[0].lstrip("# ").strip()
        chunks.append({"id": f"note-{index}", "title": title, "text": part})
    return chunks


class TfidfIndex:
    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([chunk["text"] for chunk in chunks])

    def query(self, text: str, k: int = 3) -> list[dict]:
        scores = (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()
        order = np.argsort(-scores)[:k]
        found = []
        for index in order:
            found.append({**self.chunks[int(index)], "score": float(scores[int(index)])})
        return found


def token_f1(prediction: str, reference: str) -> float:
    pred = re.findall(r"[a-z0-9]+", prediction.lower())
    ref = re.findall(r"[a-z0-9]+", reference.lower())
    if not pred or not ref:
        return 0.0
    common = sum((Counter(pred) & Counter(ref)).values())
    precision = common / len(pred)
    recall = common / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def fact_recall(prediction: str, facts: list[str]) -> float:
    if not facts:
        return 0.0
    text = prediction.lower()
    hits = sum(1 for fact in facts if fact.lower() in text)
    return hits / len(facts)


def build_messages(question: str, contexts: list[dict] | None) -> list[dict]:
    system = (
        "You grade green coffee only from the notes and the numbers you are given. "
        "If a photo cannot show moisture, screen size, or cup quality, say so. "
        "Never call a result an official ECX grade. Keep the answer under 120 words."
    )
    user = question
    if contexts:
        notes = "\n\n".join(f"[{item['title']}]\n{item['text']}" for item in contexts)
        user = f"Notes:\n{notes}\n\nQuestion:\n{question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def gguf_path() -> Path | None:
    names = (
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
    )
    for name in names:
        path = models_dir() / name
        if path.exists():
            return path
    found = sorted(models_dir().glob("*.gguf"))
    tuned = {path.name for path in (lora_gguf_path(),) if path is not None}
    for path in found:
        if path.name not in tuned and "qlora" not in path.name.lower():
            return path
    return None


def lora_gguf_path() -> Path | None:
    for name in ("qwen25-1.5b-qlora-f16.gguf", "qwen25-1.5b-qlora-q4.gguf"):
        path = models_dir() / name
        if path.exists():
            return path
    return None
