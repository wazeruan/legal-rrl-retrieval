"""CLI: run a config with --set overrides, regenerate the report, and compare two configs."""
from pathlib import Path

from typer.testing import CliRunner

from rrlir.cli import app

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
runner = CliRunner()


def test_run_with_overrides_writes_outputs(tmp_path: Path) -> None:
    result = runner.invoke(app, [
        "run", str(CONFIG_DIR / "toy_b1_bm25.yaml"),
        "--set", f"output_dir={tmp_path / 'out'}",
        "--set", f"results_dir={tmp_path / 'res'}",
        "--set", f"embedding.cache_dir={tmp_path / 'cache'}",
    ])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "metrics.json").exists()
    assert (tmp_path / "res" / "results.md").exists()


def test_report_and_compare(tmp_path: Path) -> None:
    configs = []
    for name, method in [("cli_a", "bm25"), ("cli_b", "dense_doc")]:
        path = tmp_path / f"{name}.yaml"
        path.write_text(
            f"name: {name}\n"
            f"output_dir: {tmp_path / name}\n"
            f"results_dir: {tmp_path / 'res'}\n"
            f"embedding:\n  cache_dir: {tmp_path / 'cache'}\n"
            f"retrieval:\n  method: {method}\n"
        )
        configs.append(path)
        assert runner.invoke(app, ["run", str(path)]).exit_code == 0
    report = runner.invoke(app, ["report", str(tmp_path / "res")])
    assert report.exit_code == 0, report.output
    assert "cli_a" in (tmp_path / "res" / "results.md").read_text()
    cmp = runner.invoke(app, ["compare", str(configs[0]), str(configs[1]), "--metric", "map",
                              "--n-permutations", "200"])
    assert cmp.exit_code == 0, cmp.output
    assert "p=" in cmp.output
