#!/usr/bin/env bash
# Run the real-world benchmark's image on this machine, on the synthetic sample stores.
#
# Usage:
#   benchmarks/real_world/scripts/run_docker.sh [--image IMAGE] [--work DIR] [--pods N]
#
# What it does:
#   The same image and code a Runpod pod runs, on the CPU, with no volumes rented:
#   1. Writes the two sample stores (data/sample.py) into DIR/data.
#   2. For each sample dataset, runs N worker containers side by side, sharing
#      DIR/fits as the fits volume, then the merge.
#   3. Queries each merged database with the fitsdb CLI.
#   Results, databases and report bundles stay in DIR for a look afterwards.
#
# Options:
#   --image IMAGE  Default: real-world-bench:local (scripts/build_image.sh --local).
#   --work DIR     Default: a new temporary directory.
#   --pods N       Workers per dataset. Default: 2.
#
# Costs:
#   Nothing. It takes a few minutes, most of it compiling.
set -euo pipefail

image=real-world-bench:local
work=
pods=2
while [ $# -gt 0 ]; do
	case $1 in
	--image) image=$2; shift 2 ;;
	--work) work=$2; shift 2 ;;
	--pods) pods=$2; shift 2 ;;
	-h | --help) awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; exit 0 ;;
	*) echo "run_docker.sh: unknown argument: $1 (see --help)" >&2; exit 64 ;;
	esac
done
work=${work:-$(mktemp -d)}
mkdir -p "$work/data" "$work/fits" "$work/results"
# The image runs as an unprivileged user, so the mounted directories must be writable
chmod -R a+rwX "$work"
plan=/opt/metalog_jax/benchmarks/real_world/plan.local.json
common=(--rm --platform linux/amd64 -e JAX_PLATFORMS=cpu -e "BENCH_PLAN=$plan" -e BENCH_GPU=cpu
	-v "$work/data:/data" -v "$work/fits:/fits")

echo "work: $work" >&2
docker run "${common[@]}" --entrypoint python "$image" -m benchmarks.real_world.data.sample /data >&2

for dataset in dense_sample ragged_sample; do
	run="docker-$dataset"
	pids=()
	for ((k = 0; k < pods; k++)); do
		mkdir -p "$work/results/$run-$k" && chmod a+rwX "$work/results/$run-$k"
		docker run "${common[@]}" -e "BENCH_RUN_ID=$run" -e "BENCH_DATASET=$dataset" \
			-e "BENCH_POD=$k" -e "BENCH_PODS=$pods" -v "$work/results/$run-$k:/results" \
			"$image" worker > "$work/results/$run-$k.log" 2>&1 &
		pids+=($!)
	done
	for pid in "${pids[@]}"; do
		wait "$pid" || { echo "a worker failed; see $work/results/$run-*.log" >&2; exit 1; }
	done
	mkdir -p "$work/results/$run-merge" && chmod a+rwX "$work/results/$run-merge"
	docker run "${common[@]}" -e "BENCH_RUN_ID=$run" -e "BENCH_DATASET=$dataset" \
		-v "$work/results/$run-merge:/results" "$image" merge > "$work/results/$run-merge.log" 2>&1 ||
		{ echo "the merge failed; see $work/results/$run-merge.log" >&2; exit 1; }
	echo "$dataset: $(cat "$work/results/$run-merge/merge.json" | tr -d '\n' | sed 's/  */ /g')" >&2
done

docker run "${common[@]}" --entrypoint python "$image" -m benchmarks.real_world.fitsdb \
	/fits/dense_sample.rocksdb "temp 6.67,13.33 2024" --limit 3
docker run "${common[@]}" --entrypoint python "$image" -m benchmarks.real_world.fitsdb \
	/fits/ragged_sample.rocksdb "ozone station:06-037-0004-1 2024" --limit 3
echo "done: databases in $work/fits, results and report bundles in $work/results" >&2
