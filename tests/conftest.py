"""Session setup shared by every test directory.

When JAX's persistent compilation cache is on (``JAX_COMPILATION_CACHE_DIR``),
each pytest-xdist worker keeps its own cache in a subdirectory named after its
worker ID (``gw0``, ``gw1``, ...). JAX writes a cache entry in place, with no
temporary file and rename, so a worker sharing one directory with others can
read an entry another worker is still writing; JAX then warns and compiles
again. With a directory each, no worker reads an entry while it is written.
A run without workers uses the directory as given.

JAX also keeps every function it compiles in memory for the life of the
process, and the suite compiles enough of them to exhaust a 16 GB machine, so
each process clears them after every ``_TESTS_PER_CACHE_CLEAR`` tests.
"""
# Copyright: Travis Jefferies 2026

import gc
import itertools
import os
from collections.abc import Iterator
from pathlib import Path

import jax
import pytest

# Where JAX keeps its persistent compilation cache, when it is on
_CACHE_DIR_VARIABLE = "JAX_COMPILATION_CACHE_DIR"

# The worker ID pytest-xdist sets in each worker process
_WORKER_VARIABLE = "PYTEST_XDIST_WORKER"

# Tests a process runs between clearings of JAX's compiled functions. Without
# clearing, tests/integration/test_copula.py alone grows its process to 14 GB;
# at 50 it peaks near 3 GB and takes as long as before.
_TESTS_PER_CACHE_CLEAR = 50

# Numbers the tests this process has finished, from 1
_finished_tests = itertools.count(1)


def pytest_configure() -> None:
    """Give this xdist worker its own JAX compilation cache directory.

    Runs before any test compiles, so JAX opens the cache at the new path.
    """
    cache_dir = os.environ.get(_CACHE_DIR_VARIABLE)
    worker_id = os.environ.get(_WORKER_VARIABLE)
    if cache_dir and worker_id:
        jax.config.update("jax_compilation_cache_dir", str(Path(cache_dir) / worker_id))


@pytest.fixture(autouse=True)
def _release_jax_compilations() -> Iterator[None]:
    """Clear JAX's compiled functions after every ``_TESTS_PER_CACHE_CLEAR`` tests.

    The clearing runs between tests, so a test that counts compilations sees
    only its own. The next test to call a cleared function compiles it again,
    or reads it from the persistent cache when that is on.

    Yields:
        None: While the test runs.
    """
    yield
    if next(_finished_tests) % _TESTS_PER_CACHE_CLEAR == 0:
        jax.clear_caches()
        gc.collect()
