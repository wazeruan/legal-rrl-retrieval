"""Sentence-level rhetorical role labelling scores (macro and micro F1, per label)."""
from __future__ import annotations

from collections.abc import Sequence


def rrl_scores(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]], labels: Sequence[str]) -> dict:
    """Compare per-document label sequences.

    Macro F1 averages per-label F1 over labels seen in gold or pred. Micro F1 equals accuracy
    because each sentence has exactly one label.
    """
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold documents but {len(pred)} predicted")
    g_all: list[str] = []
    p_all: list[str] = []
    for g_doc, p_doc in zip(gold, pred):
        if len(g_doc) != len(p_doc):
            raise ValueError("gold and predicted label sequences differ in length")
        g_all.extend(g_doc)
        p_all.extend(p_doc)
    if not g_all:
        return {"macro_f1": 0.0, "micro_f1": 0.0, "accuracy": 0.0, "per_label": {}}
    order = {label: i for i, label in enumerate(labels)}
    observed = sorted(set(g_all) | set(p_all), key=lambda l: (order.get(l, len(order)), l))
    per_label: dict[str, dict[str, float]] = {}
    for label in observed:
        tp = sum(1 for g, p in zip(g_all, p_all) if g == label and p == label)
        fp = sum(1 for g, p in zip(g_all, p_all) if g != label and p == label)
        fn = sum(1 for g, p in zip(g_all, p_all) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    macro = sum(v["f1"] for v in per_label.values()) / len(per_label)
    accuracy = sum(1 for g, p in zip(g_all, p_all) if g == p) / len(g_all)
    return {"macro_f1": macro, "micro_f1": accuracy, "accuracy": accuracy, "per_label": per_label}
