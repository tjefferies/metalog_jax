# metalog-jax real-world benchmark image
#
# The GPU benchmark's image, plus the real-world dependency group (zarr, numcodecs
# and rocksdict) and this benchmark. .github/workflows/real-world-bench-image.yml
# builds and pushes it to ghcr.io/tjefferies/metalog_jax/real-world-bench. Build it
# from the repository root:
#
#   docker build -f benchmarks/real_world/Dockerfile --platform linux/amd64 \
#     --build-arg GIT_SHA="$(git rev-parse HEAD)" --build-arg VERSION=3.0.0 \
#     -t real-world-bench .
#
# Runs pin the pushed image by digest. The base is pinned by digest too, so the
# libraries it brings (JAX with CUDA, numpy, metalog-jax's dependencies) are the ones
# its uv.lock pinned; the sync below adds only the real-world group.

# The GPU benchmark image this one extends, pinned by digest
FROM ghcr.io/tjefferies/metalog_jax/gpu-bench@sha256:122b7deff2caadba19424a7097d1b471adc1612f28383ba9f25f54acf375a902

ARG GIT_SHA=unknown
ARG VERSION=unknown
ARG UV_LOCK_SHA256=unknown

LABEL org.opencontainers.image.source="https://github.com/tjefferies/metalog_jax" \
      org.opencontainers.image.description="metalog-jax real-world benchmark: a metalog per location-month, at scale" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${VERSION}" \
      io.github.tjefferies.metalog-jax.uv-lock-sha256="${UV_LOCK_SHA256}"

# A pod's own disk holds SSTs while they're written; the volumes hold the data and
# the fits. The compilation cache moves to the fits volume at run time, so pods
# share it.
ENV BENCH_DATA=/data \
    BENCH_FITS=/fits \
    BENCH_RESULTS=/results \
    BENCH_SCRATCH=/tmp/real-world-sst

USER root
WORKDIR /opt/metalog_jax

# The same sync as the base image, with the real-world group added
COPY pyproject.toml uv.lock README.md ./
COPY metalog_jax ./metalog_jax
RUN uv sync --frozen --no-dev --extra gpu --group real-world --no-editable

COPY benchmarks/gpu ./benchmarks/gpu
COPY benchmarks/real_world ./benchmarks/real_world
RUN python -c "import json, os; json.dump({'git_sha': os.environ['GIT_SHA'], 'version': os.environ['VERSION'], 'uv_lock_sha256': os.environ['UV_LOCK_SHA256'], 'image': 'real-world-bench'}, open('/opt/metalog_jax/build-info.json', 'w'), indent=1)" \
    && python -c "import zarr, numcodecs, rocksdict, metalog_jax, benchmarks.real_world.run.worker"

USER 1000

ENTRYPOINT ["python", "-m", "benchmarks.real_world"]
