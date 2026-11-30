"""Collect these tests only where the real-world dependency group is installed.

``make test`` doesn't install it (and Python 3.11, which ``make lowest-deps`` uses,
can't), so there the tests are skipped; ``make test-real-world`` runs them.
"""

import importlib.util

collect_ignore_glob = (
    []
    if all(importlib.util.find_spec(name) for name in ("zarr", "rocksdict"))
    else ["test_*.py"]
)
