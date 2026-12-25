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

The local validation tests compare values that are identical only on one
platform and set of library versions, or take too long for continuous
integration, so they never run there. Such a test carries the
``release_validation`` marker, as ``@pytest.mark.release_validation`` on the
test or as
``pytestmark = pytest.mark.release_validation`` in its module, and is skipped
unless pytest is given ``--release-validation``, as in
``uv run pytest tests/validation --release-validation -q``.

The Hypothesis profiles are registered here, so that they govern every
property-based test, in tests/property and elsewhere, such as the benchmark
harness's in tests/gpu_benchmark. Choose a profile with the
``HYPOTHESIS_PROFILE`` environment variable. CI uses the default, ``ci``; the
Property Tests workflow runs tests/property with it, as ``make test-property``
does locally. The first call of each shape spends seconds compiling, so no
profile has a deadline, and strategies that fit metalogs are slow by design.
"""
# Copyright: Travis Jefferies 2026

import gc
import itertools
import os
from collections.abc import Iterator
from pathlib import Path

import jax
import pytest
from hypothesis import HealthCheck, settings

# Where JAX keeps its persistent compilation cache, when it is on
_CACHE_DIR_VARIABLE = "JAX_COMPILATION_CACHE_DIR"

# The worker ID pytest-xdist sets in each worker process
_WORKER_VARIABLE = "PYTEST_XDIST_WORKER"

# Tests a process runs between clearings of JAX's compiled functions. Without
# clearing, tests/integration/test_copula.py alone grows its process to 14 GB;
# at 50 it peaks near 3 GB and takes as long as before.
_TESTS_PER_CACHE_CLEAR = 50

# The option that runs the local validation tests, and the marker that names them
_RELEASE_VALIDATION_OPTION = "--release-validation"
_RELEASE_VALIDATION_MARKER = "release_validation"
_RELEASE_VALIDATION_SKIP_REASON = (
    f"needs {_RELEASE_VALIDATION_OPTION}; local validation only, never in CI"
)

# Settings every Hypothesis profile shares
_HYPOTHESIS_COMMON = {"deadline": None, "suppress_health_check": [HealthCheck.too_slow]}
# The variable that chooses a profile, and the profile CI uses
_HYPOTHESIS_PROFILE_VARIABLE = "HYPOTHESIS_PROFILE"
_DEFAULT_HYPOTHESIS_PROFILE = "ci"

# Reproducible: the same examples on every run (derandomize implies no database)
settings.register_profile(
    _DEFAULT_HYPOTHESIS_PROFILE, max_examples=50, derandomize=True, **_HYPOTHESIS_COMMON
)
settings.register_profile("dev", max_examples=20, **_HYPOTHESIS_COMMON)
settings.register_profile("nightly", max_examples=500, **_HYPOTHESIS_COMMON)
settings.load_profile(
    os.environ.get(_HYPOTHESIS_PROFILE_VARIABLE, _DEFAULT_HYPOTHESIS_PROFILE)
)

# Numbers the tests this process has finished, from 1
_finished_tests = itertools.count(1)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that runs the local validation tests.

    Args:
        parser: The parser of pytest's command line.
    """
    parser.addoption(
        _RELEASE_VALIDATION_OPTION,
        action="store_true",
        help="Run the tests marked release_validation, which compare values "
        "identical only on one platform and set of library versions, or take too "
        "long for continuous integration.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the validation marker and give this xdist worker its own cache.

    Runs before any test compiles, so JAX opens the cache at the new path.

    Args:
        config: The pytest configuration.
    """
    config.addinivalue_line(
        "markers",
        f"{_RELEASE_VALIDATION_MARKER}: a local validation test, skipped unless "
        f"pytest is given {_RELEASE_VALIDATION_OPTION}; never run in CI.",
    )
    cache_dir = os.environ.get(_CACHE_DIR_VARIABLE)
    worker_id = os.environ.get(_WORKER_VARIABLE)
    if cache_dir and worker_id:
        jax.config.update("jax_compilation_cache_dir", str(Path(cache_dir) / worker_id))


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip the local validation tests unless ``--release-validation`` is given.

    Args:
        config: The pytest configuration.
        items: The collected tests.
    """
    if config.getoption(_RELEASE_VALIDATION_OPTION):
        return
    skip = pytest.mark.skip(reason=_RELEASE_VALIDATION_SKIP_REASON)
    for item in items:
        if item.get_closest_marker(_RELEASE_VALIDATION_MARKER) is not None:
            item.add_marker(skip)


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
