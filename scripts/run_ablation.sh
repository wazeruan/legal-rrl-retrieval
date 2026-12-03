#!/usr/bin/env bash
# Run every toy ablation config, then regenerate the shared results table.
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in configs/toy_*.yaml; do
  echo "== ${cfg}"
  uv run rrlir run "${cfg}"
done
uv run rrlir report runs/_results
