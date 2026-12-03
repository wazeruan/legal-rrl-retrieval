"""Command-line interface: ``rrlir <command> CONFIG [--set key.path=value ...]``."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

from rrlir import pipeline
from rrlir.config import Config, load_config, parse_overrides
from rrlir.data.base import load_dataset
from rrlir.eval.report import regenerate_markdown
from rrlir.eval.significance import paired_randomisation_test
from rrlir.preprocess.sentences import prepare_document
from rrlir.tagging.llm_tagger import estimate_rerank_cost, estimate_tagging_cost, usd_cost
from rrlir.utils.common import read_json, setup_logging

app = typer.Typer(help="Rhetorical-role-aware legal case retrieval.", no_args_is_help=True)

ConfigArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="Experiment YAML.")]
SetOpt = Annotated[Optional[list[str]], typer.Option("--set", help="Override key.path=value (repeatable).")]


def _load(config: Path, overrides: Optional[list[str]]) -> Config:
    setup_logging()
    return load_config(config, parse_overrides(overrides or []))


@app.command()
def tag(config: ConfigArg, set_: SetOpt = None) -> None:
    """Tag corpus and queries with rhetorical roles."""
    pipeline.stage_tag(_load(config, set_))


@app.command("estimate-cost")
def estimate_cost(config: ConfigArg, set_: SetOpt = None) -> None:
    """Dry run, no LLM calls: count calls and estimate tokens and USD for LLM tagging (and reranking if enabled)."""
    cfg = _load(config, set_)
    ds = load_dataset(cfg.dataset)
    for doc in [*ds.corpus.values(), *ds.queries.values()]:
        prepare_document(doc, cfg.preprocess.splitter, cfg.preprocess.min_sentence_chars)
    tag = estimate_tagging_cost([*ds.corpus.values(), *ds.queries.values()], cfg.labels, cfg.tagger)
    tag_usd = usd_cost(tag["input_tokens"], tag["output_tokens"], cfg.tagger.llm)
    typer.echo(f"tagging: {tag['documents']} documents, {tag['sentences']} sentences, "
               f"{tag['calls']} calls, ~{tag['input_tokens']:,} input tokens, "
               f"~{tag['output_tokens']:,} output tokens, ~${tag_usd:.4f}")
    total_calls = tag["calls"]
    total_in, total_out, total_usd = tag["input_tokens"], tag["output_tokens"], tag_usd
    if cfg.rerank.enabled:
        n_queries = len(ds.query_subset(cfg.dataset.split))
        rr = estimate_rerank_cost(n_queries, cfg.rerank)
        rr_usd = usd_cost(rr["input_tokens"], rr["output_tokens"], cfg.rerank.llm)
        typer.echo(f"rerank ({rr['mode']}, approximate): {n_queries} queries, {rr['calls']} calls, "
                   f"~{rr['input_tokens']:,} input tokens, ~{rr['output_tokens']:,} output tokens, ~${rr_usd:.4f}")
        total_calls += rr["calls"]
        total_in += rr["input_tokens"]
        total_out += rr["output_tokens"]
        total_usd += rr_usd
    typer.echo(f"total: {total_calls} calls, ~{total_in:,} input tokens, ~{total_out:,} output tokens, "
               f"~${total_usd:.4f} (ignores caches; prices from config, 0 means unpriced)")


@app.command("train-tagger")
def train_tagger(config: ConfigArg, set_: SetOpt = None) -> None:
    """Train the supervised rhetorical-role tagger and write its checkpoint (prints dev macro-F1)."""
    from rrlir.tagging.supervised.train import train_from_config

    path, dev_f1 = train_from_config(_load(config, set_))
    typer.echo(f"checkpoint: {path}")
    typer.echo("dev macro-F1: n/a (no dev documents)" if dev_f1 is None else f"dev macro-F1: {dev_f1:.4f}")


@app.command()
def index(config: ConfigArg, set_: SetOpt = None) -> None:
    """Build the index the configured method needs."""
    pipeline.stage_index(_load(config, set_))


@app.command()
def retrieve(config: ConfigArg, set_: SetOpt = None) -> None:
    """Learn weights (if configured) and retrieve for the evaluation split."""
    pipeline.stage_retrieve(_load(config, set_))


@app.command()
def rerank(config: ConfigArg, set_: SetOpt = None) -> None:
    """Produce the final run (copies the first-stage run while reranking is disabled)."""
    pipeline.stage_rerank(_load(config, set_))


@app.command()
def evaluate(config: ConfigArg, set_: SetOpt = None) -> None:
    """Evaluate the run and update the results table."""
    pipeline.stage_evaluate(_load(config, set_))


@app.command()
def run(config: ConfigArg, set_: SetOpt = None) -> None:
    """Run every stage for one config."""
    pipeline.run_all(_load(config, set_))


@app.command()
def report(results_dir: Annotated[Path, typer.Argument(help="Directory holding results.csv.")] = Path("runs/_results")) -> None:
    """Regenerate results.md from results.csv."""
    setup_logging()
    path = regenerate_markdown(results_dir)
    typer.echo(f"wrote {path}")


@app.command()
def compare(
    config_a: ConfigArg,
    config_b: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="Second experiment YAML.")],
    metric: Annotated[str, typer.Option(help="Per-query metric name, e.g. map, mrr, ndcg@10, recall@50.")] = "map",
    n_permutations: Annotated[int, typer.Option(help="Sign-flip permutations.")] = 10000,
) -> None:
    """Paired randomisation test on a metric between two evaluated configs (reads their metrics.json)."""
    setup_logging()
    scores = []
    for path in (config_a, config_b):
        cfg = load_config(path)
        per_query = read_json(cfg.out / "metrics.json")["per_query"]
        if metric not in per_query:
            raise typer.BadParameter(f"{metric} not in {cfg.out / 'metrics.json'}")
        scores.append(per_query[metric])
    result = paired_randomisation_test(scores[0], scores[1], n_permutations=n_permutations)
    typer.echo(f"{metric}: A={config_a.stem} B={config_b.stem} "
               f"mean_diff(A-B)={result['mean_diff']:.4f} p={result['p_value']:.4f} "
               f"n={result['n_queries']} permutations={result['n_permutations']}")


if __name__ == "__main__":
    app()
