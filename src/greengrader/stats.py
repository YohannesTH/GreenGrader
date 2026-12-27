"""Defect percentages and intervals.

Two different uncertainties get mixed up in a bean photo, and this module keeps
them apart.

1. Bean-level sampling noise. If each bean were an independent draw from a lot,
   a Wilson interval is a reasonable frequentist range for a proportion.
2. Cluster dependence. Beans that shared a photo also shared a scoop, a light,
   and a tray. They are one cluster. A bean-level interval treats them as
   separate pieces of evidence and is too narrow for the lot. With one photo
   the between-photo variance is not estimable at all.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from greengrader.labels import CLASSES


def wilson_interval(successes: int, n: int, z: float = 1.96) -> dict:
    """Wilson score interval for a binomial proportion.

    Returns an empty interval when n is 0. The interval assumes independent
    Bernoulli trials and correct labels. Callers have to say so.
    """
    if n <= 0:
        return {
            "method": "wilson",
            "k": int(successes),
            "n": 0,
            "p": None,
            "low": None,
            "high": None,
            "z": z,
        }
    k = int(successes)
    n = int(n)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return {
        "method": "wilson",
        "k": k,
        "n": n,
        "p": p,
        "low": max(0.0, center - half),
        "high": min(1.0, center + half),
        "z": z,
    }


def cluster_bootstrap_interval(
    labels: list[str],
    clusters: list[str],
    target: str,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Percentile interval that resamples whole clusters, not beans.

    With fewer than two distinct clusters the interval is not identifiable:
    every resample is a copy of the only photo.
    """
    if len(labels) != len(clusters):
        raise ValueError("labels and clusters must have the same length")
    groups: dict[str, list[str]] = defaultdict(list)
    for label, cluster in zip(labels, clusters):
        groups[str(cluster)].append(label)
    keys = sorted(groups)
    point = (sum(label == target for label in labels) / len(labels)) if labels else None
    if len(keys) < 2 or not labels:
        return {
            "method": "cluster_bootstrap",
            "status": "not_identifiable",
            "reason": "Need at least two clusters (separate photos or scoops). One photo cannot estimate between-photo variance.",
            "n_clusters": len(keys),
            "n_beans": len(labels),
            "p": point,
            "low": None,
            "high": None,
        }
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.choice(len(keys), size=len(keys), replace=True)
        beans: list[str] = []
        for idx in chosen:
            beans.extend(groups[keys[int(idx)]])
        stats[i] = sum(bean == target for bean in beans) / len(beans)
    low_q = 100 * (alpha / 2)
    high_q = 100 * (1 - alpha / 2)
    return {
        "method": "cluster_bootstrap",
        "status": "ok",
        "n_clusters": len(keys),
        "n_beans": len(labels),
        "n_boot": n_boot,
        "p": point,
        "low": float(np.percentile(stats, low_q)),
        "high": float(np.percentile(stats, high_q)),
        "alpha": alpha,
    }


def summarize_labels(labels: list[str], clusters: list[str] | None = None) -> dict:
    """Counts, percentages, Wilson intervals, and cluster intervals per class."""
    n = len(labels)
    if clusters is None:
        clusters = ["photo-0"] * n
    counts = {name: int(sum(label == name for label in labels)) for name in CLASSES}
    unknown = int(sum(label not in CLASSES for label in labels))
    per_class = {}
    for name in CLASSES:
        per_class[name] = {
            "count": counts[name],
            "percentage": (100.0 * counts[name] / n) if n else None,
            "wilson": wilson_interval(counts[name], n),
            "cluster_bootstrap": cluster_bootstrap_interval(labels, clusters, name),
        }
    return {
        "n_beans": n,
        "n_clusters": len(set(clusters)) if n else 0,
        "counts": counts,
        "unknown_labels": unknown,
        "per_class": per_class,
        "limits": [
            "Wilson intervals treat each bean as an independent Bernoulli trial and treat the assigned class as true.",
            "Beans in the same photo are one cluster. The bean-level interval is too narrow as a statement about the lot.",
            "With a single photo, a cluster bootstrap cannot move: between-photo variance is not identifiable.",
            "These intervals do not include classification mistakes, screen-size error, or the difference between a photo and a weighed grading sample.",
        ],
    }
