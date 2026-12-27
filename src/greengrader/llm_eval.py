"""Compare base and base+RAG on a local GGUF. QLoRA stays not-yet-run until a notebook artifact exists.

Run one model at a time. Context is capped so the 1.5B Q4 file stays near 2 GB.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from greengrader.language import (
    TfidfIndex,
    build_messages,
    fact_recall,
    gguf_path,
    knowledge_chunks,
    load_jsonl,
    lora_gguf_path,
    token_f1,
)
from greengrader.paths import knowledge_dir, models_dir, results_dir


def _not_run(reason: str) -> dict:
    return {"status": "not_yet_run", "reason": reason, "scores": None}


def _score_rows(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "fact_recall": None, "token_f1": None}
    return {
        "n": len(rows),
        "fact_recall": sum(row["fact_recall"] for row in rows) / len(rows),
        "token_f1": sum(row["token_f1"] for row in rows) / len(rows),
    }


def _run_condition(llm, questions: list[dict], index: TfidfIndex | None) -> list[dict]:
    rows = []
    for question in questions:
        contexts = index.query(question["question"], k=3) if index is not None else None
        messages = build_messages(question["question"], contexts)
        completion = llm.create_chat_completion(
            messages=messages,
            temperature=0.0,
            max_tokens=180,
        )
        text = completion["choices"][0]["message"]["content"]
        rows.append(
            {
                "id": question["id"],
                "answer": text,
                "fact_recall": fact_recall(text, question.get("required_facts", [])),
                "token_f1": token_f1(text, question.get("reference", "")),
            }
        )
    return rows


def _open_llm(path: Path):
    from llama_cpp import Llama

    return Llama(
        model_path=str(path),
        n_ctx=2048,
        n_threads=4,
        n_gpu_layers=0,
        verbose=False,
    )


def evaluate(limit: int | None = None) -> dict:
    questions = load_jsonl(knowledge_dir() / "eval_questions.jsonl")
    if limit is not None:
        questions = questions[:limit]
    report: dict = {
        "model_family": "Qwen2.5-1.5B-Instruct",
        "conditions": {},
        "metric_note": (
            "fact_recall is the fraction of required strings present in the answer. "
            "token_f1 compares the answer with a short reference written for this repo. "
            "Neither score is a cupping result."
        ),
    }
    base = gguf_path()
    if base is None:
        reason = f"No GGUF in {models_dir()}. Base and base+RAG were not run."
        report["conditions"]["base"] = _not_run(reason)
        report["conditions"]["base_rag"] = _not_run(reason)
    else:
        try:
            llm = _open_llm(base)
        except Exception as exc:
            reason = f"Could not load {base.name}: {type(exc).__name__}: {exc}"
            report["conditions"]["base"] = _not_run(reason)
            report["conditions"]["base_rag"] = _not_run(reason)
        else:
            base_rows = _run_condition(llm, questions, None)
            report["conditions"]["base"] = {
                "status": "ran",
                "file": base.name,
                "n_gpu_layers": 0,
                "summary": _score_rows(base_rows),
                "rows": base_rows,
            }
            del llm
            gc.collect()
            llm = _open_llm(base)
            rag_rows = _run_condition(llm, questions, TfidfIndex(knowledge_chunks()))
            report["conditions"]["base_rag"] = {
                "status": "ran",
                "file": base.name,
                "retrieval": "tfidf",
                "summary": _score_rows(rag_rows),
                "rows": rag_rows,
            }
            del llm
            gc.collect()
    tuned = lora_gguf_path()
    if tuned is None:
        reason = "QLoRA notebook has not produced models/qwen25-1.5b-qlora-q4.gguf or the f16 GGUF."
        report["conditions"]["qlora"] = _not_run(reason)
        report["conditions"]["qlora_rag"] = _not_run(reason)
    else:
        try:
            llm = _open_llm(tuned)
        except Exception as exc:
            reason = f"Could not load {tuned.name}: {type(exc).__name__}: {exc}"
            report["conditions"]["qlora"] = _not_run(reason)
            report["conditions"]["qlora_rag"] = _not_run(reason)
        else:
            rows = _run_condition(llm, questions, None)
            report["conditions"]["qlora"] = {
                "status": "ran",
                "file": tuned.name,
                "n_gpu_layers": 0,
                "summary": _score_rows(rows),
                "rows": rows,
            }
            del llm
            gc.collect()
            llm = _open_llm(tuned)
            rows = _run_condition(llm, questions, TfidfIndex(knowledge_chunks()))
            report["conditions"]["qlora_rag"] = {
                "status": "ran",
                "file": tuned.name,
                "retrieval": "tfidf",
                "summary": _score_rows(rows),
                "rows": rows,
            }
            del llm
            gc.collect()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    report = evaluate(limit=args.limit)
    path = results_dir() / "llm_eval.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value.get("status") for key, value in report["conditions"].items()}))
    print(path)


if __name__ == "__main__":
    main()
