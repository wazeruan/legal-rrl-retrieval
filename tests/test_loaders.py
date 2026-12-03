"""Benchmark loaders (AILA 2019, IL-PCR, COLIEE) on tiny hand-written fixture trees."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from rrlir.config import DatasetCfg, load_config
from rrlir.data.aila import load_aila2019
from rrlir.data.base import load_dataset, natural_sorted
from rrlir.data.coliee import load_coliee
from rrlir.data.ilpcr import load_ilpcr

FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATES = Path(__file__).resolve().parents[1] / "configs" / "templates"


def _cfg(name: str, path: Path | str | None, split: str = "test") -> DatasetCfg:
    return DatasetCfg(name=name, path=None if path is None else str(path), split=split)


# ---------------------------------------------------------------- AILA 2019


def test_aila_fixture_ids_texts_and_qrels() -> None:
    ds = load_aila2019(_cfg("aila2019", FIXTURES / "aila2019"))
    assert list(ds.corpus) == ["C1", "C2", "C3"]
    assert ds.corpus["C1"].text.startswith("The appellant was terminated")
    assert list(ds.queries) == ["AILA_Q1", "AILA_Q11"]
    assert ds.queries["AILA_Q11"].text.startswith("A cheque was dishonoured")
    # rel 0 lines are dropped, so AILA_Q1 has only C1
    assert ds.qrels == {"AILA_Q1": {"C1": 1}, "AILA_Q11": {"C2": 1, "C3": 1}}
    assert all(g == 1 for rels in ds.qrels.values() for g in rels.values())


def test_aila_splits() -> None:
    ds = load_aila2019(_cfg("aila2019", FIXTURES / "aila2019"))
    assert ds.splits["train"] == ["AILA_Q1"]
    assert ds.splits["dev"] == ds.splits["train"]
    assert ds.splits["test"] == ["AILA_Q11"]
    assert ds.splits["all"] == ["AILA_Q1", "AILA_Q11"]
    assert set(ds.query_subset("test")) == {"AILA_Q11"}


def test_aila_missing_layout_message(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError) as info:
        load_aila2019(_cfg("aila2019", tmp_path / "empty"))
    msg = str(info.value)
    assert "Object_casedocs" in msg and "Query_doc.txt" in msg and "docs/DATASETS.md" in msg


def test_nonexistent_path_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="docs/DATASETS.md"):
        load_dataset(_cfg("aila2019", tmp_path / "missing"))


# ---------------------------------------------------------------- IL-PCR


def test_ilpcr_jsonl_fixture() -> None:
    ds = load_ilpcr(_cfg("ilpcr", FIXTURES / "ilpcr", split="test"))
    assert list(ds.corpus) == ["C1", "C2", "C3", "C4"]
    assert ds.corpus["C1"].sentences == ["Candidate one first sentence.", "Candidate one second sentence."]
    assert ds.corpus["C1"].text == "Candidate one first sentence. Candidate one second sentence."
    assert list(ds.queries) == ["C1", "Q9"]
    # query C1 is also candidate C1: its self-match is dropped; C99 is not in the pool: dropped
    assert ds.qrels == {"C1": {"C2": 1, "C3": 1}, "Q9": {"C4": 1}}
    assert ds.splits == {"test": ["C1", "Q9"], "all": ["C1", "Q9"]}


def test_ilpcr_query_sentences_skip_blank_lines() -> None:
    ds = load_ilpcr(_cfg("ilpcr", FIXTURES / "ilpcr", split="test"))
    assert ds.queries["C1"].sentences == ["The appellant was a probationer.", "Issue raised by the appellant."]


def test_ilpcr_json_list_variant(tmp_path: Path) -> None:
    pcr = tmp_path / "pcr"
    pcr.mkdir()
    (pcr / "dev_queries.json").write_text(json.dumps([
        {"id": "Q1", "text": ["Query judgment."], "relevant_candidates": ["D1", "Q1"]},
    ]))
    (pcr / "dev_candidates.json").write_text(json.dumps([
        {"id": "D1", "text": ["Candidate."], "relevant_candidates": None},
    ]))
    ds = load_ilpcr(_cfg("ilpcr", tmp_path, split="dev"))
    assert list(ds.corpus) == ["D1"]
    assert ds.qrels == {"Q1": {"D1": 1}}
    assert ds.splits["dev"] == ["Q1"]


def test_ilpcr_parquet_path(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pcr = tmp_path / "pcr"
    pcr.mkdir()
    pq.write_table(pa.Table.from_pylist([
        {"id": "Q1", "text": ["A query."], "relevant_candidates": ["D1"]},
    ]), pcr / "train_queries.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"id": "D1", "text": ["A candidate."], "relevant_candidates": None},
    ]), pcr / "train_candidates.parquet")
    ds = load_ilpcr(_cfg("ilpcr", tmp_path, split="train"))
    assert ds.qrels == {"Q1": {"D1": 1}}
    assert ds.corpus["D1"].sentences == ["A candidate."]


def test_ilpcr_parquet_without_pyarrow_gives_clear_error(tmp_path: Path, monkeypatch) -> None:
    pcr = tmp_path / "pcr"
    pcr.mkdir()
    (pcr / "test_queries.parquet").write_bytes(b"not really parquet")
    (pcr / "test_candidates.parquet").write_bytes(b"not really parquet")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match="uv add pyarrow"):
        load_ilpcr(_cfg("ilpcr", tmp_path, split="test"))


def test_ilpcr_rejects_unknown_split() -> None:
    with pytest.raises(ValueError, match="dataset.split"):
        load_ilpcr(_cfg("ilpcr", FIXTURES / "ilpcr", split="all"))


def test_ilpcr_missing_layout_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="test_queries") as info:
        load_ilpcr(_cfg("ilpcr", tmp_path, split="test"))
    assert "docs/DATASETS.md" in str(info.value)


# ---------------------------------------------------------------- COLIEE


def test_coliee_fixture_keeps_queries_in_corpus_and_placeholders() -> None:
    ds = load_coliee(_cfg("coliee", FIXTURES / "coliee"))
    assert list(ds.queries) == ["Q1", "Q2"]
    assert list(ds.corpus) == ["C1", "C2", "Q1", "Q2"]  # a query case can be another query's candidate
    assert "FRAGMENT_SUPPRESSED" in ds.corpus["C1"].text
    assert "FRAGMENT_SUPPRESSED" in ds.queries["Q1"].text
    # Q2 lists itself as a candidate: dropped
    assert ds.qrels == {"Q1": {"C1": 1, "C2": 1}, "Q2": {"C2": 1}}


def test_coliee_splits_are_deterministic_and_partition_queries() -> None:
    first = load_coliee(_cfg("coliee", FIXTURES / "coliee"))
    second = load_coliee(_cfg("coliee", FIXTURES / "coliee"))
    assert first.splits == second.splits
    assert first.splits["all"] == ["Q1", "Q2"]
    assert first.splits["test"] == ["Q1", "Q2"]
    assert sorted(first.splits["train"] + first.splits["dev"]) == ["Q1", "Q2"]
    assert set(first.splits["train"]).isdisjoint(first.splits["dev"])
    assert len(first.splits["dev"]) == 1  # 20% of 2 queries, at least one


def test_coliee_missing_query_file_raises(tmp_path: Path) -> None:
    files = tmp_path / "task1_train_files_2025"
    files.mkdir()
    (files / "C1.txt").write_text("Candidate.")
    (tmp_path / "task1_train_labels_2025.json").write_text(json.dumps({"Q9.txt": ["C1.txt"]}))
    with pytest.raises(FileNotFoundError, match="Q9"):
        load_coliee(_cfg("coliee", tmp_path))


def test_coliee_missing_labels_message(tmp_path: Path) -> None:
    (tmp_path / "task1_train_files_2025").mkdir()
    (tmp_path / "task1_train_files_2025" / "C1.txt").write_text("Candidate.")
    with pytest.raises(FileNotFoundError, match="labels") as info:
        load_coliee(_cfg("coliee", tmp_path))
    assert "docs/DATASETS.md" in str(info.value)


# ---------------------------------------------------------------- registry, ordering, templates


def test_registry_dispatches_to_new_loaders() -> None:
    ds = load_dataset(_cfg("aila2019", FIXTURES / "aila2019"))
    assert ds.name == "aila2019"
    ds = load_dataset(DatasetCfg(name="coliee", path=str(FIXTURES / "coliee")))
    assert ds.name == "coliee"


def test_max_docs_truncates_corpus() -> None:
    cfg = DatasetCfg(name="ilpcr", path=str(FIXTURES / "ilpcr"), split="test", max_docs=2)
    assert list(load_dataset(cfg).corpus) == ["C1", "C2"]


def test_natural_sort_orders_numbers() -> None:
    assert natural_sorted(["C10", "C2", "C1"]) == ["C1", "C2", "C10"]


@pytest.mark.parametrize("name", ["aila2019_ours1", "ilpcr_ours1", "coliee_ours1"])
def test_templates_validate(name: str) -> None:
    cfg = load_config(TEMPLATES / f"{name}.yaml")
    assert cfg.dataset.name == name.rsplit("_", 1)[0]
    assert cfg.tagger.backend == "llm"
