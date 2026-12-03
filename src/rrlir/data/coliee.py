"""COLIEE Task 1 (case law retrieval) loader.

Assumed layout, from the COLIEE task description; NOT verified against the real files. The data
is not publicly downloadable (see docs/DATASETS.md). Under ``dataset.path`` (searched recursively):

* A directory of case files ``*.txt``, e.g. ``task1_train_files_2025/``. The directory is the one
  whose name contains "files" (else the one holding the most .txt files). Id = file stem.
* One labels JSON, e.g. ``task1_train_labels_2025.json``, of the form
  ``{"<query>.txt": ["<cand>.txt", ...], ...}``. The file name must contain "label".

Queries are the keys of the labels file. The corpus is every case file, query files included:
one query case can be a noticed (relevant) case of another query. A query is never its own
candidate: self-matches are dropped from the qrels, and every retriever skips the query's own id.
Texts are kept verbatim, including ``FRAGMENT_SUPPRESSED`` placeholders.

Splits:
* ``all`` = every query. ``test`` = every query too (cfg.split="test" means use everything).
* ``dev`` = 20% of queries, ``train`` = the other 80%. The dev queries are the first 20% of the
  queries ordered by ``stable_hash(qid)``, so the split is deterministic. ``dev`` gets at least
  one query when there are two or more.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from rrlir.config import DatasetCfg
from rrlir.data.base import (
    build_qrels,
    dataset_path,
    layout_error,
    log_summary,
    natural_key,
    natural_sorted,
    read_text_file,
    visible_files,
)
from rrlir.types import Dataset, Document
from rrlir.utils.common import stable_hash

log = logging.getLogger(__name__)
NAME = "coliee"
DEV_FRACTION = 0.2


def _stem(name: str) -> str:
    name = name.strip()
    return name[:-4] if name.lower().endswith(".txt") else name


def _find_labels(root: Path) -> Path:
    hits = sorted(p for p in visible_files(root, "*.json") if "label" in p.name.lower())
    if not hits:
        raise layout_error(NAME, root, "a labels JSON (name containing 'label', e.g. task1_train_labels_2025.json)")
    if len(hits) > 1:
        raise ValueError(
            f"{NAME}: several labels files under {root}: {[str(h) for h in hits]}. "
            "Point dataset.path at the folder holding just one year."
        )
    return hits[0]


def _find_case_dir(root: Path) -> list[Path]:
    txts = visible_files(root, "*.txt")
    if not txts:
        raise layout_error(NAME, root, "case files (*.txt)")
    by_dir: dict[Path, list[Path]] = {}
    for p in txts:
        by_dir.setdefault(p.parent, []).append(p)
    named = [d for d in by_dir if "files" in d.name.lower()]
    if len(named) > 1:
        raise ValueError(f"{NAME}: several case directories under {root} ({sorted(d.name for d in named)}); "
                         "point dataset.path at one year's folder")
    # Prefer the directory named like "task1_train_files_2025"; else the one with most files.
    best = named[0] if named else max(by_dir, key=lambda d: (len(by_dir[d]), str(d)))
    log.info("%s: using case directory %s (%d files)", NAME, best, len(by_dir[best]))
    return sorted(by_dir[best])


def load_coliee(cfg: DatasetCfg) -> Dataset:
    root = dataset_path(cfg)
    labels_path = _find_labels(root)
    try:
        raw = json.loads(labels_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{NAME}: {labels_path} is not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{NAME}: {labels_path} must be a JSON object {{query.txt: [cand.txt, ...]}}")
    bad = [q for q, cands in raw.items() if cands is not None and not isinstance(cands, list)]
    if bad:
        raise ValueError(f"{NAME}: {labels_path}: values must be lists of case files; not a list for {bad[:5]}")
    labels: dict[str, list[str]] = {
        _stem(q): [_stem(c) for c in (cands or []) if str(c).strip()] for q, cands in raw.items()
    }

    case_files = {p.stem: p for p in _find_case_dir(root)}
    missing = sorted(q for q in labels if q not in case_files)
    if missing:
        raise FileNotFoundError(
            f"{NAME}: {len(missing)} query files listed in {labels_path} are missing from the case "
            f"directory, e.g. {missing[:5]}. See docs/DATASETS.md for the expected layout."
        )

    query_ids = set(labels)
    queries = {q: Document(doc_id=q, text=read_text_file(case_files[q])) for q in natural_sorted(query_ids)}
    corpus = {
        stem: Document(doc_id=stem, text=read_text_file(path))
        for stem, path in sorted(case_files.items(), key=lambda kv: natural_key(kv[0]))
    }
    pairs = [(q, c) for q, cands in labels.items() for c in cands]
    qrels = build_qrels(pairs, query_ids, set(corpus), NAME)

    qids = natural_sorted(queries)
    order = sorted(qids, key=stable_hash)
    n_dev = int(round(DEV_FRACTION * len(qids)))
    if len(qids) >= 2:
        n_dev = max(1, n_dev)
    dev = natural_sorted(order[:n_dev])
    train = natural_sorted(order[n_dev:])
    ds = Dataset(
        name=NAME,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        splits={"all": qids, "train": train, "dev": dev, "test": qids},
    )
    log_summary(ds)
    return ds
