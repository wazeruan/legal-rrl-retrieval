"""End-to-end: every toy config runs, metrics are sane, and the trec layout round-trips."""
import csv
import json
from pathlib import Path

from rrlir.config import DatasetCfg, load_config
from rrlir.data.base import load_dataset
from rrlir.data.toy import write_toy
from rrlir.pipeline import run_all

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _toy_configs() -> list[Path]:
    return sorted(CONFIG_DIR.glob("toy_*.yaml"))


def test_every_toy_config_runs_and_is_reported(tmp_path: Path) -> None:
    results = tmp_path / "res"
    c = tmp_path / "cache"
    llm = {"cache_dir": str(c / "llm"), "usage_log": str(c / "usage.jsonl")}
    overrides = {
        "results_dir": str(results),
        "embedding": {"cache_dir": str(c / "emb")},
        "tagger": {"cache_dir": str(c / "tags"), "llm": llm,
                   "supervised": {"checkpoint": str(c / "models" / "rr_tagger.pt")}},
        "rerank": {"llm": llm},
    }
    means: dict[str, dict[str, float]] = {}
    names = []
    for path in _toy_configs():
        out = tmp_path / path.stem
        cfg = load_config(path, {**overrides, "output_dir": str(out)})
        names.append(cfg.name)
        run_all(cfg)
        metrics = json.loads((out / "metrics.json").read_text())
        assert (out / "config.resolved.yaml").exists()
        assert (out / "run_first_stage.trec").exists()
        assert (out / "run_final.trec").exists()
        for value in metrics["means"].values():
            assert 0.0 <= value <= 1.0
        means[cfg.name] = metrics["means"]

    with open(results / "results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["config"] for r in rows) == sorted(names)
    assert (results / "results.md").exists()

    assert means["toy_b1_bm25"]["map"] > 0.3
    assert means["toy_ours1_role_aware"]["map"] > 0.3


def test_toy_trec_layout_round_trips(tmp_path: Path) -> None:
    root = write_toy(tmp_path / "toy_trec")
    reloaded = load_dataset(DatasetCfg(name="trec", path=str(root)))
    original = load_dataset(DatasetCfg(name="toy"))
    assert sorted(reloaded.corpus) == sorted(original.corpus)
    assert sorted(reloaded.queries) == sorted(original.queries)
    assert reloaded.qrels == original.qrels
    assert reloaded.corpus["land_0"].gold_roles == original.corpus["land_0"].gold_roles
    assert reloaded.splits["test"] == original.splits["test"]
