# Copyright: Travis Jefferies 2026
"""Setup shared by the tests and by the doctests of the package.

A ``plot`` method ends with ``fig.show()``, which displays through Plotly's
default renderer. In a plain Python process that renderer is ``"browser"``,
which opens a browser tab and serves the figure to it. Every test and doctest
therefore runs with no default renderer, so ``fig.show()`` does nothing and
the figure is checked through the value ``plot`` returns.

This file sits at the repository root so that it covers both ``tests/`` and
``pytest --doctest-modules metalog_jax/``.
"""

from collections.abc import Iterator

import plotly.io as pio
import pytest

# The value of ``plotly.io.renderers.default`` under which ``fig.show()``
# displays nothing. Plotly stores it as ``""``. A named renderer always does
# something: ``"json"``, for one, prints the figure in a plain Python process.
_NO_RENDERER = None


@pytest.fixture(autouse=True)
def _display_no_figures() -> Iterator[None]:
    """Run the test with no default Plotly renderer, then restore the previous one.

    Yields:
        None: While the test runs.
    """
    previous = pio.renderers.default
    pio.renderers.default = _NO_RENDERER
    yield
    pio.renderers.default = previous
