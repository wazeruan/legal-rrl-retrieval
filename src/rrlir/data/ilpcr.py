"""IL-PCR (prior case retrieval, inside IL-TUR) loader.

Assumed format, from the IL-TUR description; NOT verified against the real files.
Expected: the ``pcr`` folder of Exploration-Lab/IL-TUR under ``dataset.path`` (searched
recursively). Each split has its own query and candidate files. A file matches if its path
(relative to ``dataset.path``, lower-cased) contains the split name and ``quer`` (queries) or
``cand`` (candidates). Examples: ``test_queries.jsonl``, ``dev_candidates.parquet``.

Each record has:
* ``id`` (str)
* ``text``: a list of sentences (kept as ``Document.sentences``; ``text`` = joined sentences).
  A plain string is also accepted and then left unsplit.
* ``relevant_candidates``: a list of candidate ids for queries, null for candidates.

Formats: ``.jsonl``, ``.json`` (a list of records, or a dict wrapping one list), or ``.parquet``
(needs pyarrow: ``uv add pyarrow``). If one stem exists in several formats, the first of
jsonl, json, parquet wins.

One split per Dataset. The corpus is that split's candidate pool and the queries are that
split's queries. ``splits`` = {cfg.split: all queries, "all": all queries}. Since dev and test
have different pools, run weight learning and evaluation as separate configs:
``dataset.split: dev`` for learning, then ``dataset.split: test`` for evaluation with the
learned weights.

Query ids and candidate ids can overlap (a case is both a query and a candidate). The candidate
keeps its id. The query's own id is dropped from its qrels.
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
    natural_sorted,
    read_records,
    visible_files,
)
from rrlir.types import Dataset, Document

log = logging.getLogger(__name__)
NAME = "ilpcr"
SPLITS = ("train", "dev", "test")
_FORMAT_PRIORITY = {".jsonl": 0, ".json": 1, ".parquet": 2}


def _split_files(root: Path, split: str, kind: str) -> list[Path]:
    """Files whose relative path contains ``split`` and ``kind`` ("quer" or "cand")."""
    best: dict[str, Path] = {}
    for path in visible_files(root):
        suffix = path.suffix.lower()
        if suffix not in _FORMAT_PRIORITY:
            continue
        rel = str(path.relative_to(root)).lower()
        if split not in rel or kind not in rel:
            continue
        key = str(path.with_suffix(""))
        prev = best.get(key)
        if prev is None or _FORMAT_PRIORITY[suffix] < _FORMAT_PRIORITY[prev.suffix.lower()]:
            best[key] = path
    return [best[k] for k in sorted(best)]


def _as_id_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [v for v in value.replace(",", " ").split() if v]
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if v is not None and str(v).strip()]


def _record_to_doc(rec: dict, source: Path) -> Document:
    if rec.get("id") is None:
        raise ValueError(f"{NAME}: record without 'id' in {source}: {str(rec)[:120]}")
    doc_id = str(rec["id"]).strip()
    raw = rec.get("text")
    if isinstance(raw, list):
        sentences = [str(s).strip() for s in raw if s is not None and str(s).strip()]
        return Document(doc_id=doc_id, text=" ".join(sentences), sentences=sentences)
    return Document(doc_id=doc_id, text=(raw or "").strip() if isinstance(raw, str) else "")


def load_ilpcr(cfg: DatasetCfg) -> Dataset:
    split = cfg.split
    if split not in SPLITS:
        raise ValueError(f"{NAME}: dataset.split must be one of {SPLITS}, got {split!r}")
    root = dataset_path(cfg)
    qfiles = _split_files(root, split, "quer")
    cfiles = _split_files(root, split, "cand")
    if not qfiles or not cfiles:
        missing = []
        if not qfiles:
            missing.append(f"a '{split}' query file")
        if not cfiles:
            missing.append(f"a '{split}' candidate file")
        raise layout_error(
            NAME, root,
            f"{' and '.join(missing)} (names containing '{split}' and 'queries' / 'candidates', "
            f"as .jsonl, .json or .parquet, e.g. pcr/{split}_queries.jsonl and pcr/{split}_candidates.jsonl)",
        )

    corpus: dict[str, Document] = {}
    for path in cfiles:
        for rec in read_records(path):
            doc = _record_to_doc(rec, path)
            if doc.doc_id in corpus:
                log.warning("%s: duplicate candidate id %s in %s, keeping the first", NAME, doc.doc_id, path)
                continue
            corpus[doc.doc_id] = doc
    queries: dict[str, Document] = {}
    pairs: list[tuple[str, str]] = []
    for path in qfiles:
        for rec in read_records(path):
            doc = _record_to_doc(rec, path)
            if doc.doc_id in queries:
                log.warning("%s: duplicate query id %s in %s, keeping the first", NAME, doc.doc_id, path)
                continue
            queries[doc.doc_id] = doc
            pairs.extend((doc.doc_id, c) for c in _as_id_list(rec.get("relevant_candidates")))
    if not queries or not corpus:
        raise layout_error(NAME, root, f"records in the '{split}' query and candidate files")

    corpus = {d: corpus[d] for d in natural_sorted(corpus)}
    qids = natural_sorted(queries)
    ds = Dataset(
        name=NAME,
        corpus=corpus,
        queries={q: queries[q] for q in qids},
        qrels=build_qrels(pairs, set(queries), set(corpus), NAME),
        splits={split: qids, "all": qids},
    )
    log_summary(ds)
    return ds
