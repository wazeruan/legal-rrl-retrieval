"""Pipeline stages. Each stage takes a Config; artifacts live under ``cfg.out``.

tag -> index -> retrieve -> rerank -> evaluate. ``run_all`` runs them in order.
"""
from __future__ import annotations

import logging
import shutil
from collections.abc import Container
from pathlib import Path

import yaml
from tqdm import tqdm

from rrlir.config import Config
from rrlir.data.base import load_dataset, read_run_trec, write_run_trec
from rrlir.embed import build_embedder
from rrlir.embed.base import Embedder
from rrlir.eval.metrics import evaluate
from rrlir.eval.report import update_results, write_metrics
from rrlir.eval.rrl_f1 import rrl_scores
from rrlir.index.build import build_chunk_index, build_doc_index, build_role_index
from rrlir.index.store import SegmentIndex
from rrlir.llm import build_llm
from rrlir.llm.prompt_format import PURPOSE_RERANK_LISTWISE, PURPOSE_RERANK_POINTWISE
from rrlir.llm.usage import LoggedLLM
from rrlir.preprocess.sentences import prepare_document
from rrlir.retrieve.base import Retriever
from rrlir.retrieve.bm25 import BM25Retriever
from rrlir.retrieve.dense_chunk import DenseChunkRetriever
from rrlir.retrieve.dense_doc import DenseDocRetriever
from rrlir.retrieve.fusion import rrf
from rrlir.rerank import build_reranker
from rrlir.retrieve.role_aware import RoleAwareRetriever
from rrlir.tagging import build_tagger
from rrlir.types import Dataset, Qrels, Run
from rrlir.utils.common import read_json, set_seed, setup_logging, write_json
from rrlir.weights import grid_search_weights, logreg_weights

log = logging.getLogger(__name__)

TAGS = "tags.json"
RRL = "rrl.json"
RUN_FIRST = "run_first_stage.trec"
RUN_FINAL = "run_final.trec"
LEARNED = "learned_weights.json"
METRICS = "metrics.json"
RERANK_STATS = "rerank_stats.json"
_RERANK_PURPOSES = (PURPOSE_RERANK_POINTWISE, PURPOSE_RERANK_LISTWISE)

# index kinds needed by each retrieval method
_INDEX_KINDS = {"bm25": (), "dense_doc": ("doc",), "dense_chunk": ("chunk",), "role_aware": ("role",)}


def query_tag_key(qid: str, corpus_ids: Container[str]) -> str:
    """Key of a query in tags.json: ``q:<id>`` if the id collides with a corpus id, else ``<id>``."""
    return f"q:{qid}" if qid in corpus_ids else qid


def _prepare(ds: Dataset, cfg: Config) -> None:
    for doc in [*ds.corpus.values(), *ds.queries.values()]:
        prepare_document(doc, cfg.preprocess.splitter, cfg.preprocess.min_sentence_chars)


def _load_tagged(cfg: Config) -> Dataset:
    """Load the dataset, split sentences, and attach the predicted roles from tags.json."""
    ds = load_dataset(cfg.dataset)
    _prepare(ds, cfg)
    path = cfg.out / TAGS
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the tag stage first")
    tags: dict[str, list[str]] = read_json(path)
    for did, doc in ds.corpus.items():
        doc.roles = list(tags[did])
    for qid, doc in ds.queries.items():
        doc.roles = list(tags[query_tag_key(qid, ds.corpus)])
    return ds


def stage_tag(cfg: Config) -> None:
    """Tag corpus and queries, write tags.json, and rrl.json when gold roles exist."""
    ds = load_dataset(cfg.dataset)
    _prepare(ds, cfg)
    tagger = build_tagger(cfg)
    tags: dict[str, list[str]] = {}
    gold: list[list[str]] = []
    pred: list[list[str]] = []
    for did, doc in tqdm(list(ds.corpus.items()), desc="tag corpus"):
        tags[did] = tagger.tag(doc)
        doc.roles = tags[did]
        if doc.gold_roles is not None:
            gold.append(doc.gold_roles)
            pred.append(tags[did])
    for qid, doc in tqdm(list(ds.queries.items()), desc="tag queries"):
        key = query_tag_key(qid, ds.corpus)
        tags[key] = tagger.tag(doc)
        if doc.gold_roles is not None:
            gold.append(doc.gold_roles)
            pred.append(tags[key])
    write_json(cfg.out / TAGS, tags)
    if gold:
        scores = rrl_scores(gold, pred, cfg.labels)
        write_json(cfg.out / RRL, scores)
        log.info("RRL macro-F1 %.4f accuracy %.4f over %d documents", scores["macro_f1"], scores["accuracy"], len(gold))
    log.info("tagged %d corpus documents and %d queries", len(ds.corpus), len(ds.queries))


def _needed_kinds(cfg: Config) -> set[str]:
    method = cfg.retrieval.method
    methods = cfg.retrieval.fusion.components if method == "hybrid" else [method]
    kinds: set[str] = set()
    for m in methods:
        kinds.update(_INDEX_KINDS[m])
    return kinds


def _index_dir(cfg: Config, kind: str) -> Path:
    return cfg.out / "index" / kind


def _build_index(kind: str, ds: Dataset, embedder: Embedder, cfg: Config) -> SegmentIndex:
    seg = cfg.segmentation
    if kind == "doc":
        return build_doc_index(ds.corpus, embedder, cfg.retrieval.dense_doc_mode, seg.chunk_tokens,
                               cfg.embedding.max_seq_length or 512)
    if kind == "chunk":
        return build_chunk_index(ds.corpus, embedder, seg.chunk_tokens, seg.overlap_sentences,
                                 cfg.retrieval.drop_roles)
    if kind == "role":
        return build_role_index(ds.corpus, embedder, seg.chunk_tokens, seg.overlap_sentences,
                                cfg.retrieval.drop_roles)
    raise ValueError(f"unknown index kind {kind}")


def stage_index(cfg: Config) -> None:
    """Build and save the index needed by the configured method (BM25 needs none)."""
    kinds = sorted(_needed_kinds(cfg))
    if not kinds:
        log.info("method %s needs no index", cfg.retrieval.method)
        return
    ds = _load_tagged(cfg)
    embedder = build_embedder(cfg.embedding)
    for kind in kinds:
        index = _build_index(kind, ds, embedder, cfg)
        index.save(_index_dir(cfg, kind))
        log.info("saved %s index: %d rows over %d documents", kind, len(index.segments), len(index.doc_ids))


def _load_indexes(cfg: Config) -> dict[str, SegmentIndex]:
    return {k: SegmentIndex.load(_index_dir(cfg, k)) for k in sorted(_needed_kinds(cfg))}


def _role_retriever(cfg: Config, embedder: Embedder, indexes: dict[str, SegmentIndex]) -> RoleAwareRetriever:
    r = cfg.retrieval
    return RoleAwareRetriever(
        indexes["role"], embedder, cfg.labels, r.role_weights,
        missing_role=r.missing_role, query_mode=r.query_mode, query_roles=r.query_roles,
        drop_roles=r.drop_roles, chunk_tokens=cfg.segmentation.chunk_tokens,
    )


def _build_components(cfg: Config, embedder: Embedder, indexes: dict[str, SegmentIndex],
                      ds: Dataset) -> dict[str, Retriever]:
    method = cfg.retrieval.method
    names = list(cfg.retrieval.fusion.components) if method == "hybrid" else [method]
    comps: dict[str, Retriever] = {}
    for name in names:
        if name == "bm25":
            comps[name] = BM25Retriever(ds.corpus, k1=cfg.retrieval.bm25_k1, b=cfg.retrieval.bm25_b)
        elif name == "dense_doc":
            comps[name] = DenseDocRetriever(indexes["doc"], embedder)
        elif name == "dense_chunk":
            comps[name] = DenseChunkRetriever(indexes["chunk"], embedder)
        elif name == "role_aware":
            comps[name] = _role_retriever(cfg, embedder, indexes)
    return comps


def _learn_weights(cfg: Config, ds: Dataset, role: RoleAwareRetriever) -> dict[str, float]:
    lw = cfg.retrieval.learn_weights
    if not ds.splits:
        raise ValueError(f"learn_weights needs declared query splits, but dataset {ds.name!r} has none "
                         "(add splits.json, or set retrieval.learn_weights.method: none)")
    queries = ds.query_subset(lw.split)
    overlap = set(queries) & set(ds.query_subset(cfg.dataset.split))
    if overlap:
        raise ValueError(
            f"learn_weights.split {lw.split!r} shares {len(overlap)} queries with the evaluation split "
            f"{cfg.dataset.split!r}; learning on evaluated queries gives optimistic results"
        )
    qrels: Qrels = {q: ds.qrels[q] for q in queries if q in ds.qrels}
    features = role.role_features(queries)
    presence = role.role_presence()
    if lw.method == "grid":
        roles = lw.grid_roles or [r for r in cfg.labels if cfg.retrieval.role_weights.get(r, 0.0) > 0]
        weights = grid_search_weights(features, presence, qrels, cfg.labels, roles, lw.grid_step,
                                      lw.objective, cfg.retrieval.missing_role)
    else:
        weights = logreg_weights(features, presence, qrels, cfg.labels, lw.negatives_per_query, cfg.seed)
    return weights


def stage_retrieve(cfg: Config) -> None:
    """Learn role weights if configured, then retrieve for the evaluation split."""
    ds = _load_tagged(cfg)
    embedder = build_embedder(cfg.embedding)
    indexes = _load_indexes(cfg)
    comps = _build_components(cfg, embedder, indexes, ds)
    role = comps.get("role_aware")
    if isinstance(role, RoleAwareRetriever) and cfg.retrieval.learn_weights.method != "none":
        learned = _learn_weights(cfg, ds, role)
        role.weights = learned
        write_json(cfg.out / LEARNED, {"method": cfg.retrieval.learn_weights.method,
                                       "split": cfg.retrieval.learn_weights.split, "weights": learned})
        log.info("learned role weights: %s", {k: v for k, v in learned.items() if v})
    queries = ds.query_subset(cfg.dataset.split)
    k = cfg.retrieval.k
    if cfg.retrieval.method == "hybrid":
        runs: list[Run] = [comp.retrieve(queries, k) for comp in comps.values()]
        run = rrf(runs, k_rrf=cfg.retrieval.fusion.k_rrf, k=k)
    else:
        run = next(iter(comps.values())).retrieve(queries, k)
    write_run_trec(run, cfg.out / RUN_FIRST, tag=cfg.name)
    log.info("wrote %d queries to %s", len(run), cfg.out / RUN_FIRST)


def _rerank_label(cfg: Config) -> str:
    rr = cfg.rerank
    return "off" if not rr.enabled else f"{rr.mode}/{rr.representation}@{rr.top_k}"


def _usage_since(logger, before: int) -> dict:
    """Rerank LLM calls logged after position ``before`` of the usage log (billed tokens only for input/output)."""
    recs = [r for r in logger.records()[before:] if r.get("purpose") in _RERANK_PURPOSES] if logger else []
    billed = [r for r in recs if not r.get("cached")]
    return {
        "calls": len(recs),
        "cached_calls": len(recs) - len(billed),
        "input_tokens": sum(int(r.get("input_tokens", 0)) for r in billed),
        "output_tokens": sum(int(r.get("output_tokens", 0)) for r in billed),
        "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in recs), 6),
    }


def stage_rerank(cfg: Config) -> None:
    """Rerank the first-stage run with the LLM, write run_final.trec and rerank_stats.json.

    When reranking is disabled the final run is a copy of the first-stage run.
    Roles are needed only for the ``roles`` representation; ``raw`` skips tags.json.
    """
    if not cfg.rerank.enabled:
        shutil.copyfile(cfg.out / RUN_FIRST, cfg.out / RUN_FINAL)
        return
    rr = cfg.rerank
    ds = _load_tagged(cfg) if rr.representation == "roles" else load_dataset(cfg.dataset)
    if rr.representation != "roles":
        _prepare(ds, cfg)
    first = read_run_trec(cfg.out / RUN_FIRST)
    missing = [q for q in first if q not in ds.queries]
    if missing:
        raise KeyError(f"first-stage run has queries not in the dataset: {missing[:5]}")
    queries = {q: ds.queries[q] for q in first}

    client = build_llm(rr.llm)
    logger = client.logger if isinstance(client, LoggedLLM) else None
    before = len(logger.records()) if logger else 0
    reranker = build_reranker(rr, client)
    final, counters = reranker.rerank(queries, first, ds.corpus)
    write_run_trec(final, cfg.out / RUN_FINAL, tag=cfg.name)

    stats = {"config": cfg.name, "rerank": _rerank_label(cfg), "model": rr.llm.model,
             "provider": rr.llm.provider, **counters, **_usage_since(logger, before)}
    write_json(cfg.out / RERANK_STATS, stats)
    log.info("reranked %d queries (%s): %d calls, %d cached, %d parse failures",
             len(queries), _rerank_label(cfg), stats["calls"], stats["cached_calls"], counters["parse_failures"])


def stage_evaluate(cfg: Config) -> dict:
    """Evaluate the final run (or the first-stage run) on the evaluation split and update the results table."""
    ds = load_dataset(cfg.dataset)
    queries = ds.query_subset(cfg.dataset.split)
    qrels = {q: ds.qrels[q] for q in queries if q in ds.qrels}
    run_path = cfg.out / RUN_FINAL if (cfg.out / RUN_FINAL).exists() else cfg.out / RUN_FIRST
    run = read_run_trec(run_path)
    res = evaluate(run, qrels, cfg.eval.cutoffs, cfg.eval.ndcg_cutoff)
    first_res = None
    if cfg.rerank.enabled and (cfg.out / RUN_FIRST).exists():
        first_res = evaluate(read_run_trec(cfg.out / RUN_FIRST), qrels, cfg.eval.cutoffs, cfg.eval.ndcg_cutoff)
    rrl_path = cfg.out / RRL
    rrl_macro = read_json(rrl_path)["macro_f1"] if rrl_path.exists() else None
    metrics = {
        "config": cfg.name,
        "run_file": run_path.name,
        "split": cfg.dataset.split,
        "method": cfg.retrieval.method,
        "query_mode": cfg.retrieval.query_mode,
        "drop_roles": cfg.retrieval.drop_roles,
        "learn_weights": cfg.retrieval.learn_weights.method,
        "rerank": _rerank_label(cfg),
        "tagger": cfg.tagger.backend,
        "embedding": cfg.embedding.backend,
        "n_queries": res["n_queries"],
        "means": res["means"],
        "rrl_macro_f1": rrl_macro,
        "per_query": res["per_query"],
    }
    if first_res is not None:
        metrics["first_stage"] = first_res["means"]
    write_metrics(cfg.out / METRICS, metrics)
    row = {
        "config": cfg.name,
        "method": cfg.retrieval.method,
        "query_mode": cfg.retrieval.query_mode,
        "drop_roles": cfg.retrieval.drop_roles,
        "learn_weights": cfg.retrieval.learn_weights.method,
        "rerank": metrics["rerank"],
        "tagger": cfg.tagger.backend,
        "embedding": cfg.embedding.backend,
        "n_queries": res["n_queries"],
        **res["means"],
        "rrl_macro_f1": rrl_macro,
    }
    if first_res is not None:
        row["map_first_stage"] = first_res["means"]["map"]
    update_results(cfg.results_dir, row)
    log.info("evaluated %s on %s: %s", cfg.name, cfg.dataset.split,
             {k: round(v, 4) for k, v in res["means"].items()})
    return metrics


def run_all(cfg: Config) -> dict:
    """Seed, log to ``cfg.out/run.log``, save the resolved config, then run every stage."""
    set_seed(cfg.seed)
    cfg.out.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=cfg.out / "run.log")
    (cfg.out / "config.resolved.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    stage_tag(cfg)
    stage_index(cfg)
    stage_retrieve(cfg)
    stage_rerank(cfg)
    return stage_evaluate(cfg)
