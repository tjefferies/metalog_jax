# metalog-jax GPU benchmark image
#
# The image .github/workflows/gpu-bench-image.yml builds and pushes to
# ghcr.io/tjefferies/metalog_jax/gpu-bench. Build it from the repository root:
#
#   docker build -f benchmarks/gpu/Dockerfile --platform linux/amd64 \
#     --build-arg GIT_SHA="$(git rev-parse HEAD)" \
#     --build-arg UV_LOCK_SHA256="$(shasum -a 256 uv.lock | cut -d' ' -f1)" \
#     --build-arg VERSION=3.0.0 -t gpu-bench .
#
# Benchmark runs pin the pushed image by digest. The CUDA libraries come from the
# jax[cuda12] wheels that uv.lock pins, so no CUDA base image is needed: the host
# provides only the driver.

# uv and Python, pinned by version and digest. Dependabot updates these lines.
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv
FROM python:3.15.2-slim-bookworm@sha256:498829c717b1e59fc42f0e7865eafe4e04ca0f70a3769d4ae70ba218df54507c

ARG GIT_SHA=unknown
ARG VERSION=unknown
ARG UV_LOCK_SHA256=unknown

LABEL org.opencontainers.image.source="https://github.com/tjefferies/metalog_jax" \
      org.opencontainers.image.description="metalog-jax GPU benchmark: batch fitting and sampling" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${VERSION}" \
      io.github.tjefferies.metalog-jax.uv-lock-sha256="${UV_LOCK_SHA256}"

# JAX_PLATFORMS keeps the CPU too, for the correctness check. With preallocation off,
# measurements record their own peak, and XLA may use 95% of the GPU's memory. Every
# measurement runs in its own process, so the compilation cache keeps every
# compilation, however short, for the later ones to reuse.
# NVIDIA_DRIVER_CAPABILITIES' utility mounts nvidia-smi.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    JAX_PLATFORMS=cuda,cpu \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
    JAX_COMPILATION_CACHE_DIR=/tmp/jax-cache \
    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    BENCH_RESULTS=/results

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/metalog_jax

# The locked dependencies first, so that a source change reuses this layer
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra gpu --no-install-project

COPY metalog_jax ./metalog_jax
RUN uv sync --frozen --no-dev --extra gpu --no-editable

COPY benchmarks/gpu ./benchmarks/gpu
RUN python -c "import json, os; json.dump({'git_sha': os.environ['GIT_SHA'], 'version': os.environ['VERSION'], 'uv_lock_sha256': os.environ['UV_LOCK_SHA256']}, open('/opt/metalog_jax/build-info.json', 'w'), indent=1)"

# Run as an unprivileged user. /results is writable by any user, so that
# docker run --user can write results to a mounted directory.
RUN useradd --create-home --uid 1000 bench && mkdir -m 1777 /results
USER 1000

ENTRYPOINT ["python", "-m", "benchmarks.gpu.run"]
