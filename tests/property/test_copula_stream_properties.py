# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: sampling streams (US5).

Under HDR sampling with drawn coordinates:

- each variable's uniform stream is unchanged when another variable is added,
  and with the row stream ID kept so are an empirical beta model's samples of
  the other variables (FR-017);
- reordering the variables leaves both families' uniform streams unchanged, and
  permutes an empirical beta model's sample columns bit for bit (FR-018).

A stream isn't an output, so these record every call of the uniform provider,
``metalog_jax.copula.base._stream_uniforms``, with the recorder the unit sampling
tests use (``tests/unit/copula/uniform_streams.py``), and compare what it
returned with the public ``hdrprng`` at the stream's ID.

copula_helpers.py describes the datasets, fits and shared settings.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import given
from hypothesis import strategies as st

from metalog_jax.base import MetalogRandomVariableParameters
from metalog_jax.copula.enums import CopulaFamily, _UniformClamp
from metalog_jax.copula.fit import fit_copula
from metalog_jax.utils import HDRPRNGParameters, hdrprng
from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_METHODS,
    _FIXED_MIX_DATASETS,
    FEW,
    _certified_entries,
)
from tests.unit.copula import uniform_streams

# Stream comparisons are bit for bit, and a moved stream moves every draw, so a
# few draws show it. One fixed size, so the samplers compile once per (n_pad, d).
_NUM_STREAM_DRAWS = 64

# Each family's joint and copula-scale samplers; both draw the same streams
_SAMPLERS = ("rvs", "copula_rvs")

# HDR coordinates away from their defaults, so a coordinate the provider dropped
# or reset would move every stream. ``variable`` is absent: the provider sets it
# to each stream's ID. The range is the one strategies.hdr_streams() draws from,
# and trial starts at 1, the least HDRPRNGParameters accepts.
_MAX_HDR_COORDINATE = 1_000_000
_HDR_COORDINATES = st.fixed_dictionaries(
    {
        "trial": st.integers(1, _MAX_HDR_COORDINATE),
        "entity": st.integers(0, _MAX_HDR_COORDINATE),
        "time": st.integers(0, _MAX_HDR_COORDINATE),
        "agent": st.integers(0, _MAX_HDR_COORDINATE),
    }
)


def _fit_columns(dataset, entries, columns, family, row_stream_id=None):
    """Fit a copula to some of the dataset's columns, in the order given.

    Each column keeps its own data, marginal entry and variable ID, so the fit
    is the dataset's with variables left out or reordered.

    Args:
        dataset: The CopulaDataset.
        entries: The dataset's marginal entries, one per column.
        columns: The dataset's column indices to fit, in the model's order.
        family: The CopulaFamily to fit.
        row_stream_id: The empirical beta row stream ID, or None for the
            default, one above the largest variable ID fitted.

    Returns:
        MetalogCopula: The fitted model.
    """
    columns = list(columns)
    return fit_copula(
        jnp.asarray(dataset.data[:, columns]),
        [entries[j] for j in columns],
        [dataset.variable_ids[j] for j in columns],
        family=family,
        row_stream_id=row_stream_id,
    )


def _stream_ids(model):
    """The IDs of every stream a model's samplers draw.

    Args:
        model: A fitted copula.

    Returns:
        list[int]: The variable IDs, then the row stream ID if the family has
            one.
    """
    ids = [int(stream_id) for stream_id in model.variable_ids]
    if model.family == CopulaFamily.EMPIRICAL_BETA:
        ids.append(int(model.row_stream_id))
    return ids


def _hdr_rv_params(coordinates):
    """HDR sampling parameters for _NUM_STREAM_DRAWS draws.

    Args:
        coordinates: The HDR trial, entity, time and agent, by name.

    Returns:
        MetalogRandomVariableParameters: The sampling parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=HDRPRNGParameters(**coordinates), size=_NUM_STREAM_DRAWS
    )


def _hdr_stream(coordinates, stream_id):
    """The clamped HDR stream of one ID, computed from its definition.

    Draw i is the public ``hdrprng`` at trial ``trial + i`` and variable
    ``stream_id``, clamped to [EPS, 1 - EPS] (contracts/python-api.md
    § Sampling streams).

    Args:
        coordinates: The HDR trial, entity, time and agent, by name.
        stream_id: The stream's ID, the HDR ``variable`` coordinate.

    Returns:
        np.ndarray: The (_NUM_STREAM_DRAWS,) clamped uniforms.
    """
    first = HDRPRNGParameters(**coordinates).replace(variable=stream_id)

    def draw(trial):
        return hdrprng(first.replace(trial=trial))

    trials = first.trial + jnp.arange(_NUM_STREAM_DRAWS)
    eps = _UniformClamp.EPS.value
    return np.clip(np.asarray(jax.vmap(draw)(trials)), eps, 1.0 - eps)


def _assert_streams_are_hdr(drawn, coordinates):
    """Each recorded stream is the HDR stream of its ID, bit for bit.

    Args:
        drawn: Recorded uniforms by ID.
        coordinates: The HDR trial, entity, time and agent, by name.
    """
    for stream_id, uniforms in drawn.items():
        np.testing.assert_array_equal(
            uniforms, _hdr_stream(coordinates, stream_id), err_msg=f"ID {stream_id}"
        )


def _assert_streams_kept(actual, expected):
    """Every expected stream was drawn again with identical uniforms.

    Args:
        actual: Recorded uniforms by ID; it may hold other IDs too.
        expected: Recorded uniforms by ID.
    """
    for stream_id, uniforms in expected.items():
        np.testing.assert_array_equal(
            actual[stream_id], uniforms, err_msg=f"ID {stream_id}"
        )


class StreamInvariantsTest(parameterized.TestCase):
    """A variable's HDR stream depends on its ID alone (US5, FR-016 to FR-018).

    A stream never sees the marginals, so these fit the fixed marginal mix
    (_FIXED_BOUNDEDNESS) and keep JAX's caches.
    """

    @classmethod
    def setUpClass(cls):
        """Record the streams every sampler draws, for the life of the class."""
        super().setUpClass()
        cls.streams = cls.enterClassContext(uniform_streams.recorded_streams())

    @FEW
    @given(
        dataset=_FIXED_MIX_DATASETS,
        family=strategies.copula_families(),
        coordinates=_HDR_COORDINATES,
        data=st.data(),
    )
    def test_adding_a_variable_leaves_the_other_streams_unchanged(
        self, dataset, family, coordinates, data
    ):
        """The other IDs draw the same HDR streams with a variable added (FR-017).

        The variable is added at a drawn position, and its ID may be the
        largest. That would move an empirical beta model's default row stream
        ID, one above the largest variable ID, so both fits are given one drawn
        row stream ID. With the row choices kept, the other variables' samples
        are identical too: each comes from its own ranks, uniform and marginal
        (R6, R14). A Student-t model's samples aren't compared, because its
        dependence is refitted.
        """
        dim = len(dataset.boundedness)
        added = data.draw(st.integers(0, dim - 1), label="added column")
        others = [j for j in range(dim) if j != added]
        row_stream_id = None
        if family == CopulaFamily.EMPIRICAL_BETA:
            unused = set(strategies.COPULA_VARIABLE_IDS) - set(dataset.variable_ids)
            row_stream_id = data.draw(
                st.sampled_from(sorted(unused)), label="row stream ID"
            )
        entries = _certified_entries(dataset.data, dataset, _FIXED_METHODS)
        before = _fit_columns(dataset, entries, others, family, row_stream_id)
        after = _fit_columns(dataset, entries, range(dim), family, row_stream_id)
        rv_params = _hdr_rv_params(coordinates)
        for method in _SAMPLERS:
            samples, drawn = uniform_streams.sampled_with_streams(
                self.streams, lambda m=method: getattr(before, m)(rv_params)
            )
            extended, drawn_extended = uniform_streams.sampled_with_streams(
                self.streams, lambda m=method: getattr(after, m)(rv_params)
            )
            self.assertCountEqual(drawn, _stream_ids(before), msg=method)
            self.assertCountEqual(drawn_extended, _stream_ids(after), msg=method)
            _assert_streams_are_hdr(drawn, coordinates)
            _assert_streams_kept(drawn_extended, drawn)
            if family == CopulaFamily.EMPIRICAL_BETA:
                np.testing.assert_array_equal(
                    extended[:, others], samples, err_msg=method
                )

    @FEW
    @given(
        dataset=_FIXED_MIX_DATASETS,
        family=strategies.copula_families(),
        coordinates=_HDR_COORDINATES,
        data=st.data(),
    )
    def test_reordering_the_variables_keeps_streams_and_permutes_samples(
        self, dataset, family, coordinates, data
    ):
        """Same data, IDs and row stream ID, columns reordered (FR-018).

        Both families draw the same HDR streams, by ID. An empirical beta
        model's samples are identical too, with the columns reordered. A
        Student-t model's samples aren't compared: its sampling construction
        depends on variable order, so they may change (R14).
        """
        dim = len(dataset.boundedness)
        permutation = data.draw(st.permutations(range(dim)), label="permutation")
        entries = _certified_entries(dataset.data, dataset, _FIXED_METHODS)
        model = _fit_columns(dataset, entries, range(dim), family)
        reordered = _fit_columns(dataset, entries, permutation, family)
        rv_params = _hdr_rv_params(coordinates)
        for method in _SAMPLERS:
            samples, drawn = uniform_streams.sampled_with_streams(
                self.streams, lambda m=method: getattr(model, m)(rv_params)
            )
            moved, drawn_moved = uniform_streams.sampled_with_streams(
                self.streams, lambda m=method: getattr(reordered, m)(rv_params)
            )
            self.assertCountEqual(drawn, _stream_ids(model), msg=method)
            self.assertCountEqual(drawn_moved, drawn, msg=method)
            _assert_streams_are_hdr(drawn, coordinates)
            _assert_streams_kept(drawn_moved, drawn)
            if family == CopulaFamily.EMPIRICAL_BETA:
                np.testing.assert_array_equal(
                    moved, samples[:, permutation], err_msg=method
                )


if __name__ == "__main__":
    absltest.main()
