"""TREC and JSONL I/O, and the dataset registry."""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable
from pathlib import Path

from rrlir.config import DatasetCfg
from rrlir.types import Dataset, Document, Qrels, Run

log = logging.getLogger(__name__)
DATASETS_DOC = "docs/DATASETS.md"

# ---------------------------------------------------------------- TREC files


def read_qrels_trec(path: str | Path) -> Qrels:
    """Read ``qid 0 docid rel`` lines."""
    qrels: Qrels = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        qrels.setdefault(parts[0], {})[parts[2]] = int(parts[3])
    return qrels


def write_qrels_trec(qrels: Qrels, path: str | Path) -> None:
    lines = [f"{q} 0 {d} {rel}" for q in sorted(qrels) for d, rel in sorted(qrels[q].items())]
    _write_lines(path, lines)


def write_run_trec(run: Run, path: str | Path, tag: str) -> None:
    """Write ``qid Q0 docid rank score tag`` lines, ranked by score desc then doc_id."""
    lines: list[str] = []
    for q in sorted(run):
        ranked = sorted(run[q].items(), key=lambda kv: (-kv[1], kv[0]))
        for rank, (doc, score) in enumerate(ranked, start=1):
            lines.append(f"{q} Q0 {doc} {rank} {score:.6f} {tag}")
    _write_lines(path, lines)


def read_run_trec(path: str | Path) -> Run:
    run: Run = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        run.setdefault(parts[0], {})[parts[2]] = float(parts[4])
    return run


def _write_lines(path: str | Path, lines: list[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------------------------------------------------------------- JSONL documents


def read_documents(path: str | Path) -> dict[str, Document]:
    """Read ``{"doc_id", "text", optional "sentences", "roles", "meta"}`` lines.

    ``roles`` in the file are gold labels: they fill both ``roles`` and ``gold_roles``.
    """
    docs: dict[str, Document] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            roles = list(obj["roles"]) if obj.get("roles") is not None else None
            doc = Document(
                doc_id=str(obj["doc_id"]),
                text=obj["text"],
                sentences=list(obj["sentences"]) if obj.get("sentences") is not None else None,
                roles=list(roles) if roles is not None else None,
                gold_roles=list(roles) if roles is not None else None,
                meta=dict(obj.get("meta", {})),
            )
            docs[doc.doc_id] = doc
    return docs


def write_documents(path: str | Path, docs: Iterable[Document]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for doc in docs:
            obj: dict = {"doc_id": doc.doc_id, "text": doc.text}
            if doc.sentences is not None:
                obj["sentences"] = doc.sentences
            gold = doc.gold_roles if doc.gold_roles is not None else doc.roles
            if gold is not None:
                obj["roles"] = gold
            if doc.meta:
                obj["meta"] = doc.meta
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_trec_dataset(root: str | Path) -> Dataset:
    """Load a directory with corpus.jsonl, queries.jsonl, qrels.trec and optional splits.json."""
    base = Path(root)
    splits_path = base / "splits.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8")) if splits_path.exists() else {}
    return Dataset(
        name="trec",
        corpus=read_documents(base / "corpus.jsonl"),
        queries=read_documents(base / "queries.jsonl"),
        qrels=read_qrels_trec(base / "qrels.trec"),
        splits=splits,
    )


# ---------------------------------------------------------------- helpers shared by benchmark loaders


def natural_key(text: str) -> list:
    """Sort key that puts ``C2`` before ``C10``. Digit runs compare as numbers."""
    # re.split with a capturing group alternates text and digit tokens, so the types line up.
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", text)]


def natural_sorted(items: Iterable[str]) -> list[str]:
    return sorted(items, key=natural_key)


def dataset_path(cfg: DatasetCfg) -> Path:
    """The dataset root from ``cfg.path``; raises if it is missing or does not exist."""
    if not cfg.path:
        raise ValueError(f"dataset.path is required for dataset '{cfg.name}' (see {DATASETS_DOC})")
    root = Path(cfg.path).expanduser()
    if not root.exists():
        raise FileNotFoundError(
            f"{cfg.name}: dataset.path does not exist: {root}. Download and unpack the dataset "
            f"first; the expected layout is described in {DATASETS_DOC}."
        )
    return root


def layout_error(name: str, root: Path, missing: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"{name}: could not find {missing} under {root} (searched recursively). "
        f"See {DATASETS_DOC} for the expected layout."
    )


def visible_files(root: Path, pattern: str = "*") -> list[Path]:
    """Files under ``root`` matching ``pattern``, skipping hidden and macOS ``__MACOSX`` entries."""
    out = []
    for p in root.rglob(pattern):
        rel_parts = p.relative_to(root).parts
        if any(part.startswith(".") or part == "__MACOSX" for part in rel_parts):
            continue
        if p.is_file():
            out.append(p)
    return out


def read_text_file(path: Path) -> str:
    """UTF-8 (BOM tolerated), outer whitespace stripped, inner text kept verbatim."""
    return path.read_text(encoding="utf-8-sig").strip()


def read_records(path: Path) -> list[dict]:
    """Records from a ``.parquet`` file (needs pyarrow), a ``.json`` file, or a ``.jsonl`` file.

    A JSON file may hold a list of records or a dict wrapping one list. Blank lines are skipped.
    """
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                f"reading {path} needs pyarrow, which is not installed. Run `uv add pyarrow` in the "
                "project, or export the split to JSONL and point the config at that file."
            ) from exc
        return [dict(r) for r in pq.read_table(path).to_pylist()]

    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        return []
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = None  # not one JSON value: treat as JSONL below
    if isinstance(obj, dict):
        if "id" in obj:
            return [obj]
        wrapped = [v for v in obj.values() if isinstance(v, list)]
        obj = wrapped[0] if wrapped else [obj]
    if isinstance(obj, list):
        bad = [i for i, r in enumerate(obj) if not isinstance(r, dict) or "id" not in r]
        if bad:
            raise ValueError(f"{path}: records must be objects with an 'id' field; record(s) {bad[:5]} are not")
        return obj
    records: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: not valid JSON ({exc})") from exc
        if isinstance(rec, dict):
            records.append(rec)
    return records


def build_qrels(
    pairs: Iterable[tuple[str, str]],
    query_ids: set[str],
    corpus_ids: set[str],
    name: str,
) -> Qrels:
    """``(query, candidate)`` pairs become graded qrels with relevance 1.

    A query never counts as its own candidate, so self-matches are dropped. Pairs with an
    unknown query or a candidate missing from the corpus are dropped too. Each drop is counted
    and logged once. Queries with no remaining pairs get no entry.
    """
    qrels: Qrels = {}
    self_matches = unknown_query = missing_cand = 0
    for q, c in pairs:
        if q not in query_ids:
            unknown_query += 1
        elif c == q:
            self_matches += 1
        elif c not in corpus_ids:
            missing_cand += 1
        else:
            qrels.setdefault(q, {})[c] = 1
    if self_matches or unknown_query or missing_cand:
        log.warning(
            "%s: dropped qrel pairs: %d self-matches, %d unknown query, %d candidate not in corpus",
            name, self_matches, unknown_query, missing_cand,
        )
    return {q: qrels[q] for q in natural_sorted(qrels)}


def log_summary(ds: Dataset) -> None:
    """Log corpus and query counts and the average number of relevant candidates per query."""
    counts = [sum(1 for g in ds.qrels.get(q, {}).values() if g >= 1) for q in ds.queries]
    avg = sum(counts) / len(counts) if counts else 0.0
    log.info(
        "%s: %d docs, %d queries, avg relevant/query %.2f (%d queries with no relevant doc); splits: %s",
        ds.name, len(ds.corpus), len(ds.queries), avg, sum(1 for c in counts if c == 0),
        {k: len(v) for k, v in ds.splits.items()},
    )


# ---------------------------------------------------------------- registry


def _load_toy(cfg: DatasetCfg) -> Dataset:
    from rrlir.data.toy import build_toy

    return build_toy()


def _load_trec(cfg: DatasetCfg) -> Dataset:
    if not cfg.path:
        raise ValueError("dataset.path is required for the trec format")
    return load_trec_dataset(cfg.path)


def _load_aila2019(cfg: DatasetCfg) -> Dataset:
    from rrlir.data.aila import load_aila2019

    return load_aila2019(cfg)


def _load_ilpcr(cfg: DatasetCfg) -> Dataset:
    from rrlir.data.ilpcr import load_ilpcr

    return load_ilpcr(cfg)


def _load_coliee(cfg: DatasetCfg) -> Dataset:
    from rrlir.data.coliee import load_coliee

    return load_coliee(cfg)


_LOADERS: dict[str, Callable[[DatasetCfg], Dataset]] = {
    "toy": _load_toy,
    "trec": _load_trec,
    "aila2019": _load_aila2019,
    "ilpcr": _load_ilpcr,
    "coliee": _load_coliee,
}


def load_dataset(cfg: DatasetCfg) -> Dataset:
    """Load the dataset named in the config. Corpus truncation (``max_docs``) keeps the first ids in sorted order."""
    if cfg.name not in _LOADERS:
        raise NotImplementedError(
            f"no loader for dataset '{cfg.name}' yet; convert it to the trec layout and use name: trec"
        )
    ds = _LOADERS[cfg.name](cfg)
    if cfg.max_docs is not None:
        keep = sorted(ds.corpus)[: cfg.max_docs]
        ds.corpus = {d: ds.corpus[d] for d in keep}
    return ds
