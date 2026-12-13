"""Session setup shared by every test directory.

When JAX's persistent compilation cache is on (``JAX_COMPILATION_CACHE_DIR``),
each pytest-xdist worker keeps its own cache in a subdirectory named after its
worker ID (``gw0``, ``gw1``, ...). JAX writes a cache entry in place, with no
temporary file and rename, so a worker sharing one directory with others can
read an entry another worker is still writing; JAX then warns and compiles
again. With a directory each, no worker reads an entry while it is written.
A run without workers uses the directory as given.
"""
# Copyright: Travis Jefferies 2026

import os
from pathlib import Path

import jax

# Where JAX keeps its persistent compilation cache, when it is on
_CACHE_DIR_VARIABLE = "JAX_COMPILATION_CACHE_DIR"

# The worker ID pytest-xdist sets in each worker process
_WORKER_VARIABLE = "PYTEST_XDIST_WORKER"


def pytest_configure() -> None:
    """Give this xdist worker its own JAX compilation cache directory.

    Runs before any test compiles, so JAX opens the cache at the new path.
    """
    cache_dir = os.environ.get(_CACHE_DIR_VARIABLE)
    worker_id = os.environ.get(_WORKER_VARIABLE)
    if cache_dir and worker_id:
        jax.config.update("jax_compilation_cache_dir", str(Path(cache_dir) / worker_id))
