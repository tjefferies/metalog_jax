#!/usr/bin/env bash
# Render benchmarks/real_world/REPORT.md from the fetched runs.
#
# Usage:
#   benchmarks/real_world/scripts/report.sh [RUN]
#
# What it does:
#   - With RUN, first fetches that run's results, if they aren't here yet
#     (python -m benchmarks.real_world.launch fetch RUN, which needs RUNPOD_API_KEY).
#   - Then renders REPORT.md and its charts from every fetched run in
#     benchmarks/real_world/results/, keeping each dataset's latest run.
#
# Rendering needs matplotlib, which isn't one of the repository's dependencies, so
# uv adds it for this command only. It costs nothing.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
cd "$repo"

if [[ $# -gt 1 ]]; then
  echo "usage: $0 [RUN]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  run="$1"
  if ! compgen -G "benchmarks/real_world/results/$run/report-*.json" > /dev/null; then
    uv run --group real-world python -m benchmarks.real_world.launch fetch "$run"
  fi
fi
uv run --group real-world --with matplotlib python -m benchmarks.real_world.report.render
