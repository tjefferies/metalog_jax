#!/usr/bin/env bash
# Run the real-world benchmark on Runpod: a thin wrapper around its launcher.
#
# Usage:
#   benchmarks/real_world/scripts/run_runpod.sh COMMAND [ARGS...]
#
# Commands (each is a dry run without --run):
#   volume create|show|grow   the fits network volume
#   run --dataset DS --pods N --image IMAGE@sha256:...   start (or resume) a dataset
#   status RUN [--terminate-finished]                    follow a run
#   merge RUN [--run]                                    build the database
#   fetch RUN                                            download results, end the merge pod
#   cleanup [--run]                                      list or end this benchmark's pods
#
#   python -m benchmarks.real_world.launch --help has every option.
#
# Requires:
#   RUNPOD_API_KEY in the environment (it's never printed), and for `run`,
#   REAL_WORLD_DATA_VOLUME (or --data-volume): the transformed volume's ID.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
	awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
	exit 0
fi
[ -n "${RUNPOD_API_KEY:-}" ] || { echo "run_runpod.sh: set RUNPOD_API_KEY" >&2; exit 64; }
exec uv run --group real-world python -m benchmarks.real_world.launch "$@"
