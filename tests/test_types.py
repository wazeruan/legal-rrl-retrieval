import pytest

from rrlir.types import Dataset, Document


def _ds(splits):
    qs = {q: Document(q, "t") for q in ("q1", "q2")}
    return Dataset("x", corpus={}, queries=qs, qrels={}, splits=splits)


def test_unknown_split_raises_instead_of_returning_all_queries():
    with pytest.raises(ValueError, match="no query split 'dev'"):
        _ds({"test": ["q1"]}).query_subset("dev")


def test_declared_split_and_all():
    ds = _ds({"test": ["q1"]})
    assert list(ds.query_subset("test")) == ["q1"]
    assert list(ds.query_subset("all")) == ["q1", "q2"]


def test_dataset_without_splits_uses_every_query():
    assert list(_ds({}).query_subset("test")) == ["q1", "q2"]


def test_weight_learning_refuses_to_learn_on_evaluated_queries(tmp_path):
    from rrlir.config import load_config
    from rrlir.pipeline import run_all

    cfg = load_config("configs/toy_ours1_learned_grid.yaml", {
        "output_dir": str(tmp_path / "o"), "results_dir": str(tmp_path / "r"),
        "embedding": {"cache_dir": str(tmp_path / "e")},
        "dataset": {"split": "all"},  # overlaps the dev learning split
    })
    with pytest.raises(ValueError, match="shares 2 queries"):
        run_all(cfg)
