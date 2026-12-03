"""Results table: one row per config in results.csv, rendered to results.md."""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from rrlir.utils.common import write_json

ID_FIELDS = ["config", "method", "query_mode", "drop_roles", "learn_weights", "rerank", "tagger", "embedding", "n_queries"]
_CSV = "results.csv"
_MD = "results.md"


def write_metrics(path: str | Path, metrics: dict) -> None:
    write_json(path, metrics)


def update_results(results_dir: str | Path, row: dict[str, Any]) -> None:
    """Insert or replace the row keyed by ``row['config']``, then regenerate results.md."""
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    rows = [r for r in _read_rows(directory) if r.get("config") != str(row["config"])]
    rows.append({k: _raw(v) for k, v in row.items()})
    rows.sort(key=lambda r: r["config"])
    fields = _fields(rows)
    with open(directory / _CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})
    regenerate_markdown(directory)


def regenerate_markdown(results_dir: str | Path) -> Path:
    """Rewrite results.md from results.csv (metric columns to 4 decimals, rows sorted by config name)."""
    directory = Path(results_dir)
    rows = sorted(_read_rows(directory), key=lambda r: r["config"])
    fields = _fields(rows)
    lines = ["| " + " | ".join(fields) + " |", "|" + "|".join("---" for _ in fields) + "|"]
    for r in rows:
        cells = [_cell(r.get(k, ""), numeric=k not in ID_FIELDS) for k in fields]
        lines.append("| " + " | ".join(cells) + " |")
    path = directory / _MD
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _read_rows(directory: Path) -> list[dict[str, str]]:
    path = directory / _CSV
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _natural_key(name: str) -> list[object]:
    """Sort key that orders ``recall@10`` before ``recall@100``."""
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def _fields(rows: list[dict[str, str]]) -> list[str]:
    extra = sorted({k for r in rows for k in r} - set(ID_FIELDS), key=_natural_key)
    return list(ID_FIELDS) + extra


def _raw(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    return str(value)


def _cell(value: str, numeric: bool) -> str:
    if numeric and value != "":
        try:
            return f"{float(value):.4f}"
        except ValueError:
            return value
    return value
