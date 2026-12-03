"""Command-line interface: ``rrlir <command> CONFIG [--set key.path=value ...]``."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

from rrlir import pipeline
from rrlir.config import Config, load_config, parse_overrides
from rrlir.eval.report import regenerate_markdown
from rrlir.eval.significance import paired_randomisation_test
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
