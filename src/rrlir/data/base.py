"""TREC and JSONL I/O, and the dataset registry."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path

from rrlir.config import DatasetCfg
from rrlir.types import Dataset, Document, Qrels, Run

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


# ---------------------------------------------------------------- registry


def _load_toy(cfg: DatasetCfg) -> Dataset:
    from rrlir.data.toy import build_toy

    return build_toy()


def _load_trec(cfg: DatasetCfg) -> Dataset:
    if not cfg.path:
        raise ValueError("dataset.path is required for the trec format")
    return load_trec_dataset(cfg.path)


_LOADERS: dict[str, Callable[[DatasetCfg], Dataset]] = {"toy": _load_toy, "trec": _load_trec}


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
