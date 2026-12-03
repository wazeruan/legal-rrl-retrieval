"""FIRE AILA 2019 Task 1 (prior case retrieval) loader.

Format checked against the real Zenodo release (md5 07f9621e385ff0d4540ce8dfd76b0c21) on 2026-12-02:
2914 case docs, 50 queries, 195 relevant pairs; the judgments file has CRLF line endings.
Expected: the unzipped ``AILA_2019_dataset.zip`` under ``dataset.path``. The three items are
searched recursively, so an extra top-level folder is fine.

* ``Object_casedocs/C<n>.txt``: one candidate case per file. Id = file stem. Text = file content.
* ``Query_doc.txt``: one query per line, ``AILA_Q<n>||<fact description>``. Queries are short
  fact descriptions with no roles, so use ``retrieval.query_mode: whole``.
* ``relevance_judgments_priorcases.txt``: lines ``AILA_Q<n> Q0 C<n> <0|1>``. Only rel > 0 is kept.

Splits (by query number):
* ``train`` = AILA_Q1..Q10, ``test`` = the rest (Q11..Q50, the original task split).
* ``dev`` = a copy of ``train``. AILA has no dev set, so weight learning on ``dev`` uses the 10
  train queries.
* ``all`` = every query.
"""
from __future__ import annotations

import logging
import re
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

log = logging.getLogger(__name__)
NAME = "aila2019"
TRAIN_MAX_NUMBER = 10  # AILA_Q1..Q10 are the train split
_QNUM = re.compile(r"Q(\d+)$")


def _find(root: Path, name: str, want_dir: bool = False) -> Path | None:
    """First (sorted) file or directory called ``name`` under ``root``, ignoring hidden entries."""
    if want_dir:
        hits = [p for p in root.rglob(name) if p.is_dir()]
        hits = [p for p in hits if not any(part.startswith(".") or part == "__MACOSX"
                                           for part in p.relative_to(root).parts)]
    else:
        hits = visible_files(root, name)
    hits = sorted(hits)
    if len(hits) > 1:
        log.warning("%s: several matches for %s, using %s", NAME, name, hits[0])
    return hits[0] if hits else None


def _query_number(qid: str) -> int | None:
    m = _QNUM.search(qid)
    return int(m.group(1)) if m else None


def load_aila2019(cfg: DatasetCfg) -> Dataset:
    root = dataset_path(cfg)
    casedocs = _find(root, "Object_casedocs", want_dir=True)
    query_file = _find(root, "Query_doc.txt")
    qrel_file = _find(root, "relevance_judgments_priorcases.txt")

    missing = [
        label for label, found in [
            ("Object_casedocs/ directory", casedocs),
            ("Query_doc.txt", query_file),
            ("relevance_judgments_priorcases.txt", qrel_file),
        ] if found is None
    ]
    if missing:
        raise layout_error(
            NAME, root,
            f"{', '.join(missing)} (expected the unzipped AILA_2019_dataset.zip: "
            "Object_casedocs/C<n>.txt, Query_doc.txt, relevance_judgments_priorcases.txt)",
        )

    corpus: dict[str, Document] = {}
    for path in sorted(casedocs.glob("*.txt"), key=lambda p: natural_key(p.stem)):
        if not path.is_file():
            continue
        corpus[path.stem] = Document(doc_id=path.stem, text=read_text_file(path))
    if not corpus:
        raise layout_error(NAME, root, f"any *.txt case files in {casedocs}")

    queries: dict[str, Document] = {}
    skipped = 0
    for lineno, line in enumerate(query_file.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        qid, sep, text = line.partition("||")
        qid = qid.strip()
        if not sep or not qid:
            skipped += 1
            log.warning("%s: %s:%d has no 'AILA_Q<n>||' prefix, skipped", NAME, query_file, lineno)
            continue
        queries[qid] = Document(doc_id=qid, text=text.strip())
    if not queries:
        raise layout_error(NAME, root, f"query lines of the form AILA_Q<n>||<text> in {query_file}")

    pairs: list[tuple[str, str]] = []
    for lineno, line in enumerate(qrel_file.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 4:
            log.warning("%s: %s:%d has fewer than 4 fields, skipped", NAME, qrel_file, lineno)
            continue
        try:
            rel = int(parts[3])
        except ValueError:
            log.warning("%s: %s:%d relevance %r is not an integer, skipped", NAME, qrel_file, lineno, parts[3])
            continue
        if rel > 0:
            pairs.append((parts[0], parts[2]))
    qrels = build_qrels(pairs, set(queries), set(corpus), NAME)

    qids = natural_sorted(queries)
    train = [q for q in qids if _query_number(q) is not None and _query_number(q) <= TRAIN_MAX_NUMBER]
    train_set = set(train)
    test = [q for q in qids if q not in train_set]
    if skipped:
        log.warning("%s: %d malformed query lines skipped in %s", NAME, skipped, query_file)
    ds = Dataset(
        name=NAME,
        corpus=corpus,
        queries={q: queries[q] for q in qids},
        qrels=qrels,
        splits={"all": qids, "train": train, "dev": list(train), "test": test},
    )
    log_summary(ds)
    return ds
