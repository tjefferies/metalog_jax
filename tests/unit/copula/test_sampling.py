# Copyright: Travis Jefferies 2026
"""Tests for the copula's random streams, keyed by stable variable IDs.

Each variable's uniforms come from its own stream, keyed by its ID and never by
its column position (research.md R14, spec FR-018):

- With jax.random, variable j draws
  ``_jax_uniforms(jax.random.fold_in(PRNGKey(seed), variable_ids[j]), size)``.
- With the HDR generator, variable j draws with the HDR ``variable`` coordinate
  ``variable_ids[j]``, and draw i uses trial ``trial + i``; the entity, time and
  agent coordinates are the caller's.
- The empirical beta row choice draws from the stream of ``row_stream_id`` in
  the same way, and picks row min(floor(u_row * n), n - 1) (research.md R6).
- Every uniform is clamped to [``_UniformClamp.EPS``, 1 - EPS] (FR-019).

The streams are observed through the private uniform provider of
``metalog_jax.copula.base``, ``_stream_uniforms(prng_params, stream_ids, size)``,
which returns a (size, k) array whose column k is the clamped stream of
``stream_ids[k]``. The empirical beta model's sampling is checked against it:
variable j's copula sample is the inverse regularized incomplete beta of the
chosen row's rank at u_j. Because each variable's sample depends only on its own
rank, uniform and marginal, refitting with the columns reordered gives samples
identical with the columns permuted.

The Student-t sampler draws exactly d uniforms per draw, one from each
variable's ID stream, the same streams an empirical beta model of the same IDs
draws, and no stream for a mixing variable (research.md R10). Its copula sample
is the sequential construction of R10 applied to those uniforms. The streams it
draws are also recorded, by wrapping the provider, so a refit with the columns
reordered can be shown to draw identical streams, for the joint model and for
an EQUAL-conditioned scenario. Its samples may change under a reordering
(FR-018), so they aren't compared.

The HDR streams are checked against the public ``hdrprng`` evaluated at each
draw's coordinates, not against the provider. Identical uniforms must give
identical samples with either generator (FR-017): the streams an HDR sampling
call draws are recorded and replayed into the same call made with jax.random
parameters, and the two sample tables are compared. A conditioned scenario
keys each non-``EQUAL`` variable by its ID, and an ``EQUAL`` variable draws
nothing: its column repeats its value, and changing its ID moves no sample.

The seed and the HDR coordinates are leaves of the sampling parameters, and
``size`` is static, so ``jax.vmap`` of ``rvs`` or ``copula_rvs`` over stacked
parameters draws a batch (FR-016). Each slice of the batch must be identical to
sampling with that slice's parameters alone, for both families, joint and
conditional. A batch of four slices of 500 draws is checked as well as a small
one: XLA's code for a kernel depends on the kernel's shape, and that batch is
one whose shapes rounded about 1 empirical beta sample in 100 differently from
the slice alone, before each slice was mapped through the sampler on its own.

The batching rule that does this must not cost the samplers their derivatives:
the samples are still differentiated through the marginals' coefficients, in
forward and in reverse mode.

"Identical" is bit-for-bit, on one backend (research.md R22).
"""

import contextlib
import functools
import importlib
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.base.core import _jax_uniforms
from metalog_jax.copula._special import betaincinv
from metalog_jax.copula.base import _stream_uniforms
from metalog_jax.copula.enums import ConditionMode, CopulaFamily, _UniformClamp
from metalog_jax.copula.fit import fit_copula
from metalog_jax.utils import (
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
    hdrprng,
)

_SEED = 20261211
_SAMPLE_SEED = 7
_NUM_ROWS = 200
_SIZE = 500
_IDS = (101, 205, 330)
_ADDED_ID = 400
_FIXED_ROW_STREAM_ID = 999
_CORRELATION = 0.6

# The model returns its copula samples from logits, logit(v) = log(v) - log(1 - v)
# taken from the two-sided inverse beta, mapped back to v at the edge, so v can
# differ from betaincinv's x by a few ulps. A wrong row moves a rank by at least
# 1 and v by about 1 / n; a wrong stream moves every value. 1e-12 relative is
# the inverse beta's own accuracy target (research.md R1) and catches both.
_COPULA_SAMPLE_RTOL = 1e-12

# Student-t: nu is fixed, so the fit doesn't profile it.
_STUDENT_T_DF = 5.0
# The Student-t copula samples against R10's construction rebuilt with scipy's t
# quantile and CDF. The two t implementations differ by a few ulps per step,
# compounded through the sequential construction and the Cholesky product; a
# wrong stream moves every value by order 1.
_STUDENT_T_SAMPLE_RTOL = 1e-8
# The EQUAL-conditioned scenario: the middle variable is held at the value of
# its marginal's quantile here; the others are FREE.
_EQUAL_COLUMN = 1
_EQUAL_PROBABILITY = 0.4
# The ID the EQUAL variable takes in the refit that shows it draws nothing. It
# is below max(_IDS), so the default row stream ID stays where it was.
_REPLACED_EQUAL_ID = 206

# HDR coordinates away from their defaults, so a coordinate the provider
# dropped or reset would move every stream.
_HDR_TRIAL = 11
_HDR_ENTITY = 3
_HDR_TIME = 2
_HDR_AGENT = 5
# Draws skipped to show that draw i uses trial ``trial + i``.
_HDR_TRIAL_OFFSET = 7

# Batches of sampling parameters: one coordinate takes these values, and the
# others stay fixed. The draws per slice are few, because bit equality with the
# slice sampled alone doesn't need more.
_BATCH_SIZE = 16
_BATCH_VALUES = (3, 8, 21)
# A batch of four slices of _SIZE draws. Under a plain jax.vmap the inverse
# beta's tiles of 128 points become (4, 128), a shape XLA compiles to code that
# rounds a few points per thousand differently from a (128,) tile.
_WIDE_BATCH_VALUES = (3, 8, 21, 34)
# The interval the first variable is conditioned on, as probabilities of its
# marginal.
_INTERVAL_PROBABILITIES = (0.2, 0.7)
_HDR_COORDINATES = ("trial", "entity", "time", "agent")

_FAMILIES = (
    ("empirical_beta", CopulaFamily.EMPIRICAL_BETA),
    ("student_t", CopulaFamily.STUDENT_T),
)
# Each family's joint and copula-scale samplers, as (family name, method).
_FAMILY_SAMPLERS = tuple(
    (name, method) for name, _ in _FAMILIES for method in ("rvs", "copula_rvs")
)


def _data(num_columns):
    """Fixed correlated normal data, (n, num_columns).

    Args:
        num_columns: The number of columns d.

    Returns:
        np.ndarray: Equicorrelated normal rows from a seeded generator.
    """
    rng = np.random.default_rng(_SEED)
    shared = rng.standard_normal((_NUM_ROWS, 1))
    own = rng.standard_normal((_NUM_ROWS, num_columns))
    return np.sqrt(_CORRELATION) * shared + np.sqrt(1.0 - _CORRELATION) * own


def _marginal():
    """The marginal entry every column is fitted with: an unbounded metalog.

    Returns:
        MetalogParameters: Unbounded, five terms, the default Feasible method.
    """
    return MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=5,
    )


def _fit(data, variable_ids, row_stream_id=None):
    """Fits an empirical beta copula with the default marginal entry.

    Args:
        data: (n, d) data.
        variable_ids: d distinct non-negative IDs.
        row_stream_id: The row stream ID, or None for the default.

    Returns:
        EmpiricalBetaMetalogCopula: The fitted model.
    """
    return fit_copula(
        jnp.asarray(data),
        _marginal(),
        list(variable_ids),
        row_stream_id=row_stream_id,
    )


def _fit_student_t(data, variable_ids):
    """Fits a Student-t copula with the default marginal entry and a fixed nu.

    Args:
        data: (n, d) data.
        variable_ids: d distinct non-negative IDs.

    Returns:
        StudentTMetalogCopula: The fitted model.
    """
    return fit_copula(
        jnp.asarray(data),
        _marginal(),
        list(variable_ids),
        family=CopulaFamily.STUDENT_T,
        df=_STUDENT_T_DF,
    )


def _jax_params(size=_SIZE):
    """jax.random sampling parameters.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: A fixed seed and the given size.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=_SAMPLE_SEED), size=size
    )


def _expected_stream(stream_id, size=_SIZE):
    """The clamped jax.random stream of one ID, computed from its definition.

    Args:
        stream_id: The stream's ID.
        size: The number of draws.

    Returns:
        np.ndarray: The (size,) clamped uniforms.
    """
    key = jax.random.fold_in(jax.random.PRNGKey(_SAMPLE_SEED), stream_id)
    eps = _UniformClamp.EPS.value
    return np.clip(np.asarray(_jax_uniforms(key, size)), eps, 1.0 - eps)


def _hdr_prng(trial=_HDR_TRIAL):
    """HDR parameters with the fixed entity, time and agent coordinates.

    Args:
        trial: The first trial.

    Returns:
        HDRPRNGParameters: The parameters, with ``variable`` left at its default
        for the provider to replace by each stream's ID.
    """
    return HDRPRNGParameters(
        trial=trial, entity=_HDR_ENTITY, time=_HDR_TIME, agent=_HDR_AGENT
    )


def _hdr_params(size=_SIZE):
    """HDR sampling parameters.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: The fixed coordinates and the given size.
    """
    return MetalogRandomVariableParameters(prng_params=_hdr_prng(), size=size)


def _batch_member_params(coordinate, value, size=_BATCH_SIZE):
    """Sampling parameters with one seed or HDR coordinate set.

    Args:
        coordinate: ``"seed"`` for jax.random, or the name of an HDR coordinate.
        value: The coordinate's value.
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: ``size`` draws from jax.random with
        that seed, or from HDR with that coordinate and the others fixed.
    """
    if coordinate == "seed":
        prng_params = JaxUniformDistributionParameters(seed=value)
    else:
        prng_params = _hdr_prng().replace(**{coordinate: value})
    return MetalogRandomVariableParameters(prng_params=prng_params, size=size)


def _stacked(trees):
    """Stacks pytrees of one structure into a batch along a new leading axis.

    Args:
        trees: The pytrees, one per slice of the batch.

    Returns:
        The pytree whose every leaf is the stack of the given trees' leaves.
    """
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *trees)


@functools.cache
def _expected_hdr_stream(stream_id, size=_SIZE, trial=_HDR_TRIAL):
    """The clamped HDR stream of one ID, computed from its definition.

    Draw i is ``hdrprng`` at trial ``trial + i`` and variable ``stream_id``.

    Args:
        stream_id: The stream's ID, the HDR ``variable`` coordinate.
        size: The number of draws.
        trial: The first trial.

    Returns:
        np.ndarray: The (size,) clamped uniforms, read-only because cached.
    """

    def draw(each_trial):
        return hdrprng(_hdr_prng(each_trial).replace(variable=stream_id))

    eps = _UniformClamp.EPS.value
    trials = trial + jnp.arange(size)
    stream = np.clip(np.asarray(jax.vmap(draw)(trials)), eps, 1.0 - eps)
    stream.flags.writeable = False
    return stream


def _expected_hdr_uniforms(stream_ids, size=_SIZE):
    """The clamped HDR streams of the given IDs, one per column.

    Args:
        stream_ids: The stream IDs, one per column.
        size: The number of draws.

    Returns:
        np.ndarray: The (size, len(stream_ids)) uniforms.
    """
    streams = [_expected_hdr_stream(int(stream_id), size) for stream_id in stream_ids]
    return np.stack(streams, axis=1)


def _hdr_provider(stream_ids, size=_SIZE, trial=_HDR_TRIAL):
    """The provider's HDR uniforms for the given stream IDs.

    Args:
        stream_ids: The stream IDs, one per column.
        size: The number of draws.
        trial: The first trial.

    Returns:
        np.ndarray: The (size, len(stream_ids)) uniforms.
    """
    ids = jnp.asarray(stream_ids, dtype=jnp.int64)
    return np.asarray(_stream_uniforms(_hdr_prng(trial), ids, size))


def _provider(stream_ids, size=_SIZE):
    """The provider's jax.random uniforms for the given stream IDs.

    Args:
        stream_ids: The stream IDs, one per column.
        size: The number of draws.

    Returns:
        np.ndarray: The (size, len(stream_ids)) uniforms.
    """
    params = JaxUniformDistributionParameters(seed=_SAMPLE_SEED)
    ids = jnp.asarray(stream_ids, dtype=jnp.int64)
    return np.asarray(_stream_uniforms(params, ids, size))


def _assert_trees_identical(first, second):
    """Asserts that two pytrees have one structure and identical leaves.

    Args:
        first: A pytree.
        second: Another pytree.
    """
    first_leaves, first_tree = jax.tree.flatten(first)
    second_leaves, second_tree = jax.tree.flatten(second)
    assert first_tree == second_tree, (first_tree, second_tree)
    for first_leaf, second_leaf in zip(first_leaves, second_leaves, strict=True):
        np.testing.assert_array_equal(first_leaf, second_leaf)


@contextlib.contextmanager
def _patched_provider(wrap):
    """Replaces ``_stream_uniforms`` wherever a family module holds it.

    The samplers run under module-level ``jax.jit``, whose cached traces would
    skip the replacement, so the caches are cleared on entry, and on exit so no
    trace of the replacement outlives the context. The Student-t module is
    imported here, not at the top, so the other tests run without it.

    Args:
        wrap: A function from the real provider to its replacement.

    Yields:
        None: While the replacement is in place.
    """
    modules = [
        importlib.import_module(f"metalog_jax.copula.{name}")
        for name in ("base", "empirical_beta", "student_t")
    ]
    replacement = wrap(modules[0]._stream_uniforms)
    with contextlib.ExitStack() as stack:
        stack.callback(jax.clear_caches)
        for module in modules:
            if hasattr(module, "_stream_uniforms"):
                stack.enter_context(
                    mock.patch.object(module, "_stream_uniforms", replacement)
                )
        jax.clear_caches()
        yield


@contextlib.contextmanager
def _recorded_streams():
    """Records every stream a sampler draws, keyed by its ID.

    Wraps the provider so each call records its IDs and the uniforms it
    returns. The recording goes through ``jax.debug.callback``, so it works
    traced or eager.

    Yields:
        dict[int, np.ndarray]: Filled with each drawn stream's (size,) uniforms
        by ID. A stream drawn twice must give identical uniforms both times.
    """
    streams = {}

    def store(stream_ids, uniforms):
        for stream_id, column in zip(
            np.asarray(stream_ids).tolist(), np.asarray(uniforms).T, strict=True
        ):
            if stream_id in streams:
                np.testing.assert_array_equal(column, streams[stream_id])
            streams[stream_id] = column

    def recording(original):
        def record(prng_params, stream_ids, size, **options):
            uniforms = original(prng_params, stream_ids, size, **options)
            jax.debug.callback(store, stream_ids, uniforms)
            return uniforms

        return record

    with _patched_provider(recording):
        yield streams


@contextlib.contextmanager
def _replayed_streams(streams):
    """Feeds recorded streams to every sampler, whatever its PRNG parameters.

    The provider is replaced by a lookup: column k is the recorded stream of
    ``stream_ids[k]``, and NaN for an ID that wasn't recorded, so a sampler
    that asks for another stream can't pass. The IDs may be traced, so the
    lookup is by comparison, not by key.

    Args:
        streams: Each stream's (size,) uniforms by ID, as recorded.

    Yields:
        None: While the recorded streams are served.
    """
    known = sorted(streams)
    known_ids = jnp.asarray(known, dtype=jnp.int64)
    table = jnp.asarray(np.stack([streams[stream_id] for stream_id in known], axis=1))

    def replaying(original):
        del original

        def replay(prng_params, stream_ids, size, **options):
            del prng_params, size, options
            matches = jnp.asarray(stream_ids)[:, None] == known_ids[None, :]
            columns = table[:, jnp.argmax(matches, axis=1)]
            return jnp.where(jnp.any(matches, axis=1), columns, jnp.nan)

        return replay

    with _patched_provider(replaying):
        yield


def _sampled_with_streams(sample):
    """One sampling call's samples and the streams it draws.

    Args:
        sample: A function of no arguments that samples.

    Returns:
        tuple: The samples as an np.ndarray, and each drawn stream's (size,)
        uniforms by ID.
    """
    with _recorded_streams() as streams:
        samples = np.asarray(jax.block_until_ready(sample()))
        jax.effects_barrier()
    return samples, dict(streams)


def _streams_drawn(sample):
    """The streams one sampling call draws, by ID.

    Args:
        sample: A function of no arguments that samples.

    Returns:
        dict[int, np.ndarray]: Each drawn stream's (size,) uniforms by ID.
    """
    _, streams = _sampled_with_streams(sample)
    return streams


def _assert_streams_are_hdr(drawn, stream_ids):
    """Asserts that each given ID's recorded stream is its HDR stream.

    Args:
        drawn: Recorded uniforms by ID.
        stream_ids: The IDs to check.
    """
    for stream_id in stream_ids:
        np.testing.assert_array_equal(
            drawn[int(stream_id)], _expected_hdr_stream(int(stream_id))
        )


def _assert_streams_identical(actual, expected):
    """Asserts that two recordings drew the same IDs with identical uniforms.

    Args:
        actual: Uniforms by ID.
        expected: Uniforms by ID.
    """
    assert sorted(actual) == sorted(expected), (sorted(actual), sorted(expected))
    for stream_id, column in expected.items():
        np.testing.assert_array_equal(actual[stream_id], column)


def _expected_empirical_beta_copula_samples(model, uniforms=None):
    """The empirical beta copula samples the streams determine, from R6.

    Args:
        model: A fitted empirical beta model.
        uniforms: The (size, d + 1) uniforms of the variable IDs' streams and
            then the row stream, or None for the jax.random streams.

    Returns:
        np.ndarray: The (size, d) copula samples.
    """
    if uniforms is None:
        ids = [int(stream_id) for stream_id in model.variable_ids]
        uniforms = _provider([*ids, int(model.row_stream_id)])
    num_rows = int(model.num_rows)
    rows = np.minimum(np.floor(uniforms[:, -1] * num_rows), num_rows - 1)
    ranks = np.asarray(model.ranks)[rows.astype(int)]
    variable_uniforms = uniforms[:, :-1]
    samples, _ = betaincinv(
        jnp.asarray(ranks),
        jnp.asarray(num_rows + 1.0 - ranks),
        jnp.asarray(variable_uniforms),
        jnp.asarray(1.0 - variable_uniforms),
    )
    return np.asarray(samples)


def _expected_student_t_copula_samples(model, uniforms=None):
    """The Student-t copula samples the ID streams determine, from R10.

    With the Cholesky factor L of P and variable k's uniform u_k from its ID's
    stream: z_1 = t_nu^-1(u_1), z_k = sqrt((nu + sum_{i<k} z_i^2) / (nu + k - 1))
    * t_{nu+k-1}^-1(u_k), X = L z, and v_j = t_nu(X_j) kept in [EPS, 1 - EPS].

    Args:
        model: A fitted Student-t model.
        uniforms: The (size, d) uniforms of the variable IDs' streams, or None
            for the jax.random streams.

    Returns:
        np.ndarray: The (size, d) copula samples.
    """
    if uniforms is None:
        uniforms = _provider([int(stream_id) for stream_id in model.variable_ids])
    nu = float(model.df)
    z = np.empty_like(uniforms)
    squares = np.zeros(len(uniforms))
    for k in range(uniforms.shape[1]):
        scale = np.sqrt((nu + squares) / (nu + k))
        z[:, k] = scale * stats.t.ppf(uniforms[:, k], nu + k)
        squares += z[:, k] ** 2
    samples = stats.t.cdf(z @ np.asarray(model.cholesky).T, nu)
    eps = _UniformClamp.EPS.value
    return np.clip(samples, eps, 1.0 - eps)


def _equal_condition(model, variable_ids, equal_id, value):
    """Conditions a model with one variable EQUAL and the others FREE.

    Args:
        model: A fitted model of either family.
        variable_ids: The model's IDs, in column order.
        equal_id: The ID of the EQUAL variable.
        value: The EQUAL variable's value, read from ``lower``.

    Returns:
        ConditionalMetalogCopula: The family's scenario.
    """
    equal = np.asarray(variable_ids) == equal_id
    modes = np.where(equal, ConditionMode.EQUAL.value, ConditionMode.FREE.value)
    lower = np.where(equal, value, 0.0)
    return model.condition(
        jnp.asarray(modes, dtype=jnp.int64),
        jnp.asarray(lower, dtype=jnp.float64),
        jnp.zeros(len(variable_ids), dtype=jnp.float64),
    )


def _interval_condition(model):
    """Conditions an empirical beta model with its first variable in an interval.

    Args:
        model: A fitted empirical beta model.

    Returns:
        ConditionalMetalogCopula: The scenario with variable 0 between its
        marginal's quantiles at ``_INTERVAL_PROBABILITIES`` and the others FREE.
    """
    low, high = model.marginals[0].ppf(jnp.asarray(_INTERVAL_PROBABILITIES))
    modes = np.full(model.dim, ConditionMode.FREE.value)
    modes[0] = ConditionMode.INTERVAL.value
    lower = np.zeros(model.dim)
    lower[0] = float(low)
    upper = np.zeros(model.dim)
    upper[0] = float(high)
    return model.condition(
        jnp.asarray(modes, dtype=jnp.int64), jnp.asarray(lower), jnp.asarray(upper)
    )


def _assert_batch_is_each_member_alone(test_case, sampler, members):
    """Asserts that the mapped sampler gives each member's own samples.

    Args:
        test_case: The running test case.
        sampler: A model's ``rvs`` or ``copula_rvs``, or a scenario's ``rvs``.
        members: The sampling parameters of each slice, which must differ.
    """
    mapped = np.asarray(jax.vmap(sampler)(_stacked(members)))
    test_case.assertEqual(mapped.shape, (len(members), members[0].size, len(_IDS)))
    test_case.assertTrue(np.all(np.isfinite(mapped)))
    for index, member in enumerate(members):
        with test_case.subTest(member=index):
            np.testing.assert_array_equal(mapped[index], np.asarray(sampler(member)))
    for index in range(1, len(members)):
        with test_case.subTest(differs_from_first=index):
            test_case.assertFalse(np.array_equal(mapped[index], mapped[0]))


def _first_column_sum(model, coefficients):
    """The sum of the first variable's samples, given its coefficients.

    Args:
        model: A fitted model.
        coefficients: The first marginal's coefficients.

    Returns:
        jax.Array: The scalar sum of the first column of ``_BATCH_SIZE`` samples.
    """
    first = model.marginals[0].replace(a=coefficients)
    moved = model.replace(marginals=(first, *model.marginals[1:]))
    return jnp.sum(moved.rvs(_batch_member_params("seed", _SAMPLE_SEED))[:, 0])


def _fit_family(family, data, variable_ids):
    """Fits a copula of the given family with the default marginal entry.

    Args:
        family: The copula family.
        data: (n, d) data.
        variable_ids: d distinct non-negative IDs.

    Returns:
        MetalogCopula: The family's fitted model.
    """
    if family is CopulaFamily.STUDENT_T:
        return _fit_student_t(data, variable_ids)
    return _fit(data, variable_ids)


def _equal_value(model):
    """The value the EQUAL column is held at: its marginal's fixed quantile.

    Args:
        model: A fitted model whose column ``_EQUAL_COLUMN`` is conditioned.

    Returns:
        float: The marginal's quantile at ``_EQUAL_PROBABILITY``.
    """
    marginal = model.marginals[_EQUAL_COLUMN]
    return float(marginal.ppf(jnp.asarray(_EQUAL_PROBABILITY)))


def _stream_ids(model):
    """The IDs of every stream a model's joint sampler draws.

    Args:
        model: A fitted model of either family.

    Returns:
        list[int]: The variable IDs, then the row stream ID if the family has
        one.
    """
    ids = [int(stream_id) for stream_id in model.variable_ids]
    if hasattr(model, "row_stream_id"):
        ids.append(int(model.row_stream_id))
    return ids


class UniformProviderTest(parameterized.TestCase):
    """The provider's streams are keyed by ID, clamped, and independent."""

    @parameterized.named_parameters(
        ("two_ids", (101, 205)),
        ("three_ids", _IDS),
        ("zero_and_large", (0, 2**31 - 1)),
    )
    def test_each_column_is_its_ids_stream(self, stream_ids):
        """Column k is the clamped fold_in stream of stream_ids[k]."""
        uniforms = _provider(stream_ids)
        self.assertEqual(uniforms.shape, (_SIZE, len(stream_ids)))
        for column, stream_id in enumerate(stream_ids):
            np.testing.assert_array_equal(
                uniforms[:, column], _expected_stream(stream_id)
            )

    def test_uniforms_lie_in_the_clamp_range(self):
        """Every uniform lies in [EPS, 1 - EPS]."""
        eps = _UniformClamp.EPS.value
        uniforms = _provider(_IDS, size=20_000)
        self.assertGreaterEqual(uniforms.min(), eps)
        self.assertLessEqual(uniforms.max(), 1.0 - eps)

    def test_adding_an_id_leaves_the_other_streams_identical(self):
        """A stream doesn't depend on which other IDs are drawn with it."""
        np.testing.assert_array_equal(
            _provider((*_IDS, _ADDED_ID))[:, : len(_IDS)], _provider(_IDS)
        )

    def test_reordering_ids_permutes_the_columns(self):
        """A stream doesn't depend on its ID's position."""
        permutation = [2, 0, 1]
        reordered = tuple(_IDS[index] for index in permutation)
        np.testing.assert_array_equal(
            _provider(reordered), _provider(_IDS)[:, permutation]
        )


class HdrProviderTest(parameterized.TestCase):
    """The provider's HDR streams are keyed by ID and counted by trial."""

    @parameterized.named_parameters(
        ("two_ids", (101, 205)),
        ("three_ids", _IDS),
        ("zero_and_large", (0, 2**31 - 1)),
    )
    def test_each_column_is_its_ids_stream(self, stream_ids):
        """Column k is hdrprng at variable stream_ids[k] and trial trial + i."""
        uniforms = _hdr_provider(stream_ids)
        self.assertEqual(uniforms.shape, (_SIZE, len(stream_ids)))
        np.testing.assert_array_equal(uniforms, _expected_hdr_uniforms(stream_ids))

    def test_draw_i_uses_trial_plus_i(self):
        """Starting some trials later gives the same draws, that many sooner."""
        later = _hdr_provider(
            _IDS, size=_SIZE - _HDR_TRIAL_OFFSET, trial=_HDR_TRIAL + _HDR_TRIAL_OFFSET
        )
        np.testing.assert_array_equal(later, _hdr_provider(_IDS)[_HDR_TRIAL_OFFSET:])

    def test_repeated_draws_are_identical(self):
        """The same parameters and IDs give the same uniforms."""
        np.testing.assert_array_equal(_hdr_provider(_IDS), _hdr_provider(_IDS))

    def test_adding_an_id_leaves_the_other_streams_identical(self):
        """The streams of 101, 205 and 330 don't move when 400 is added."""
        np.testing.assert_array_equal(
            _hdr_provider((*_IDS, _ADDED_ID))[:, : len(_IDS)], _hdr_provider(_IDS)
        )

    def test_reordering_ids_permutes_the_columns(self):
        """A stream doesn't depend on its ID's position."""
        permutation = [2, 0, 1]
        reordered = tuple(_IDS[index] for index in permutation)
        np.testing.assert_array_equal(
            _hdr_provider(reordered), _hdr_provider(_IDS)[:, permutation]
        )


class EmpiricalBetaStreamTest(parameterized.TestCase):
    """The empirical beta sampler draws from the ID and row streams."""

    @classmethod
    def setUpClass(cls):
        """Fits the models the tests share."""
        super().setUpClass()
        cls.data = _data(len(_IDS))
        cls.model = _fit(cls.data, _IDS)
        cls.model_two = _fit(cls.data[:, :2], _IDS[:2])
        cls.model_fixed_row = _fit(cls.data, _IDS, _FIXED_ROW_STREAM_ID)

    @parameterized.named_parameters(
        ("two_variables_default_row_stream", "model_two"),
        ("three_variables_default_row_stream", "model"),
        ("three_variables_given_row_stream", "model_fixed_row"),
    )
    def test_copula_rvs_draws_from_the_id_and_row_streams(self, model_name):
        """Each value inverts its chosen row's beta at its ID's uniform."""
        model = getattr(self, model_name)
        np.testing.assert_allclose(
            np.asarray(model.copula_rvs(_jax_params())),
            _expected_empirical_beta_copula_samples(model),
            rtol=_COPULA_SAMPLE_RTOL,
        )

    def test_samples_lie_in_the_clamp_range(self):
        """Copula samples stay in [EPS, 1 - EPS], and joint samples are finite."""
        eps = _UniformClamp.EPS.value
        params = _jax_params(size=20_000)
        copula_samples = np.asarray(self.model.copula_rvs(params))
        self.assertGreaterEqual(copula_samples.min(), eps)
        self.assertLessEqual(copula_samples.max(), 1.0 - eps)
        self.assertTrue(np.all(np.isfinite(np.asarray(self.model.rvs(params)))))

    def test_a_higher_added_id_moves_the_default_row_stream(self):
        """Adding ID 330 above 101 and 205 moves the row stream from 206 to 331."""
        self.assertEqual(int(self.model_two.row_stream_id), max(_IDS[:2]) + 1)
        self.assertEqual(int(self.model.row_stream_id), max(_IDS) + 1)
        before = _provider([int(self.model_two.row_stream_id)])
        after = _provider([int(self.model.row_stream_id)])
        self.assertFalse(np.array_equal(before, after))

    @parameterized.named_parameters(
        ("copula_rvs", "copula_rvs"),
        ("rvs", "rvs"),
    )
    def test_adding_a_variable_with_a_given_row_stream_keeps_the_others(self, method):
        """With the row stream fixed, the other variables' samples are identical.

        Each column's ranks and marginal come from that column alone, and each
        variable's sample from its own rank, uniform and marginal (R6, R14).
        """
        model_two = _fit(self.data[:, :2], _IDS[:2], _FIXED_ROW_STREAM_ID)
        two = np.asarray(getattr(model_two, method)(_jax_params()))
        three = np.asarray(getattr(self.model_fixed_row, method)(_jax_params()))
        np.testing.assert_array_equal(three[:, :2], two)


class ReorderingTest(parameterized.TestCase):
    """Reordering the columns permutes the empirical beta samples exactly."""

    @parameterized.named_parameters(
        ("two_variables_swapped", 2, (1, 0), None),
        ("three_variables_rotated", 3, (2, 0, 1), None),
        ("three_variables_given_row_stream", 3, (1, 2, 0), _FIXED_ROW_STREAM_ID),
    )
    def test_reordered_fit_permutes_samples_and_marginals(
        self, num_columns, permutation, row_stream_id
    ):
        """Same data, IDs and row stream, columns reordered: identical results."""
        data = _data(num_columns)
        ids = _IDS[:num_columns]
        model = _fit(data, ids, row_stream_id)
        reordered = _fit(
            data[:, list(permutation)],
            [ids[index] for index in permutation],
            row_stream_id,
        )
        np.testing.assert_array_equal(reordered.row_stream_id, model.row_stream_id)
        for method in ("rvs", "copula_rvs"):
            with self.subTest(method=method):
                original = np.asarray(getattr(model, method)(_jax_params()))
                moved = np.asarray(getattr(reordered, method)(_jax_params()))
                np.testing.assert_array_equal(moved, original[:, list(permutation)])
        for position, index in enumerate(permutation):
            with self.subTest(marginal=position):
                _assert_trees_identical(
                    reordered.marginals[position], model.marginals[index]
                )


class StudentTStreamTest(absltest.TestCase):
    """The Student-t sampler draws one uniform per variable from its ID stream."""

    @classmethod
    def setUpClass(cls):
        """Fits the Student-t and empirical beta models the tests share."""
        super().setUpClass()
        cls.data = _data(len(_IDS))
        cls.model = _fit_student_t(cls.data, _IDS)
        cls.empirical_beta = _fit(cls.data, _IDS)

    def test_copula_rvs_follow_the_construction_on_the_id_streams(self):
        """Variable k's uniform is its ID's stream, fed through R10 in order."""
        np.testing.assert_allclose(
            np.asarray(self.model.copula_rvs(_jax_params())),
            _expected_student_t_copula_samples(self.model),
            rtol=_STUDENT_T_SAMPLE_RTOL,
        )

    def test_draws_the_empirical_beta_streams_of_the_same_ids(self):
        """Exactly the d ID streams, identical to the empirical beta model's."""
        empirical_beta = _streams_drawn(
            lambda: self.empirical_beta.copula_rvs(_jax_params())
        )
        for method in ("rvs", "copula_rvs"):
            with self.subTest(method=method):
                drawn = _streams_drawn(
                    lambda method=method: getattr(self.model, method)(_jax_params())
                )
                self.assertCountEqual(drawn, _IDS)
                for stream_id in _IDS:
                    np.testing.assert_array_equal(
                        drawn[stream_id], empirical_beta[stream_id]
                    )
                    np.testing.assert_array_equal(
                        drawn[stream_id], _expected_stream(stream_id)
                    )


class StudentTReorderingTest(parameterized.TestCase):
    """Reordering keeps every Student-t stream; samples aren't compared (R14).

    The sequential construction depends on variable order, so the samples may
    change (FR-018). Only the uniform streams are guaranteed: each refit must
    draw the same streams, by ID.
    """

    def _models(self, permutation):
        """The model and its refit with the columns reordered.

        Args:
            permutation: The new column order, as old column indices.

        Returns:
            tuple: (model, reordered model, reordered IDs).
        """
        data = _data(len(permutation))
        ids = _IDS[: len(permutation)]
        moved_ids = tuple(ids[index] for index in permutation)
        model = _fit_student_t(data, ids)
        reordered = _fit_student_t(data[:, list(permutation)], moved_ids)
        return model, reordered, moved_ids

    @parameterized.named_parameters(
        ("two_variables_swapped", (1, 0)),
        ("three_variables_rotated", (2, 0, 1)),
    )
    def test_reordered_refit_keeps_the_joint_streams(self, permutation):
        """Same data and IDs, columns reordered: identical streams by ID."""
        model, reordered, _ = self._models(permutation)
        for method in ("rvs", "copula_rvs"):
            with self.subTest(method=method):
                _assert_streams_identical(
                    _streams_drawn(
                        lambda m=method: getattr(reordered, m)(_jax_params())
                    ),
                    _streams_drawn(lambda m=method: getattr(model, m)(_jax_params())),
                )
        for label, each in (("original", model), ("reordered", reordered)):
            with self.subTest(follows_streams=label):
                np.testing.assert_allclose(
                    np.asarray(each.copula_rvs(_jax_params())),
                    _expected_student_t_copula_samples(each),
                    rtol=_STUDENT_T_SAMPLE_RTOL,
                )

    @parameterized.named_parameters(
        ("two_variables_swapped", (1, 0)),
        ("three_variables_rotated", (2, 0, 1)),
    )
    def test_reordered_refit_keeps_the_equal_scenario_streams(self, permutation):
        """Same data, IDs and EQUAL condition, columns reordered: same streams.

        Every FREE variable draws its own ID's stream in both orders.
        """
        model, reordered, moved_ids = self._models(permutation)
        ids = _IDS[: len(permutation)]
        equal_id = ids[_EQUAL_COLUMN]
        value = _equal_value(model)
        scenario = _equal_condition(model, ids, equal_id, value)
        moved = _equal_condition(reordered, moved_ids, equal_id, value)
        drawn = _streams_drawn(lambda: scenario.rvs(_jax_params()))
        _assert_streams_identical(
            _streams_drawn(lambda: moved.rvs(_jax_params())), drawn
        )
        for stream_id in ids:
            if stream_id != equal_id:
                with self.subTest(stream_id=stream_id):
                    np.testing.assert_array_equal(
                        drawn[stream_id], _expected_stream(stream_id)
                    )


class HdrSamplingTest(parameterized.TestCase):
    """Both families' samplers draw the HDR streams of their IDs."""

    @classmethod
    def setUpClass(cls):
        """Fits one model of each family on the same data and IDs."""
        super().setUpClass()
        data = _data(len(_IDS))
        cls.empirical_beta = _fit(data, _IDS)
        cls.student_t = _fit_student_t(data, _IDS)

    @parameterized.named_parameters(
        ("empirical_beta_rvs", "empirical_beta", "rvs"),
        ("empirical_beta_copula_rvs", "empirical_beta", "copula_rvs"),
        ("student_t_rvs", "student_t", "rvs"),
        ("student_t_copula_rvs", "student_t", "copula_rvs"),
    )
    def test_each_variable_draws_its_ids_stream(self, model_name, method):
        """Exactly the ID streams, and the row stream where the family has one.

        Both families are checked against one reference, so an empirical beta
        model and a Student-t model of the same IDs draw the same streams.
        """
        model = getattr(self, model_name)
        drawn = _streams_drawn(lambda: getattr(model, method)(_hdr_params()))
        self.assertCountEqual(drawn, _stream_ids(model))
        _assert_streams_are_hdr(drawn, _stream_ids(model))

    def test_empirical_beta_row_choice_uses_the_row_stream(self):
        """Each value inverts the beta of the row the row stream chooses."""
        model = self.empirical_beta
        np.testing.assert_allclose(
            np.asarray(model.copula_rvs(_hdr_params())),
            _expected_empirical_beta_copula_samples(
                model, _expected_hdr_uniforms(_stream_ids(model))
            ),
            rtol=_COPULA_SAMPLE_RTOL,
        )

    def test_student_t_copula_rvs_follow_the_construction(self):
        """Variable k's uniform is its ID's HDR stream, fed through R10 in order."""
        np.testing.assert_allclose(
            np.asarray(self.student_t.copula_rvs(_hdr_params())),
            _expected_student_t_copula_samples(
                self.student_t, _expected_hdr_uniforms(_IDS)
            ),
            rtol=_STUDENT_T_SAMPLE_RTOL,
        )

    @parameterized.named_parameters(
        ("empirical_beta_rvs", "empirical_beta", "rvs"),
        ("empirical_beta_copula_rvs", "empirical_beta", "copula_rvs"),
        ("student_t_rvs", "student_t", "rvs"),
        ("student_t_copula_rvs", "student_t", "copula_rvs"),
    )
    def test_repeated_samples_are_identical(self, model_name, method):
        """The same HDR parameters give the same samples."""
        sampler = getattr(getattr(self, model_name), method)
        np.testing.assert_array_equal(
            np.asarray(sampler(_hdr_params())), np.asarray(sampler(_hdr_params()))
        )


class HdrConditionalTest(parameterized.TestCase):
    """A scenario keys its non-EQUAL variables by ID; EQUAL draws nothing."""

    def _scenario(self, family, variable_ids):
        """The scenario with the middle variable EQUAL, and the value it holds.

        Args:
            family: The copula family.
            variable_ids: The three IDs, in column order.

        Returns:
            tuple: (scenario, the EQUAL variable's value).
        """
        model = _fit_family(family, _data(len(variable_ids)), variable_ids)
        value = _equal_value(model)
        scenario = _equal_condition(
            model, variable_ids, variable_ids[_EQUAL_COLUMN], value
        )
        return scenario, value

    @parameterized.named_parameters(*_FAMILIES)
    def test_non_equal_variables_draw_their_ids_streams(self, family):
        """Each FREE variable, and the row choice, draws its own ID's stream."""
        scenario, _ = self._scenario(family, _IDS)
        drawn = _streams_drawn(lambda: scenario.rvs(_hdr_params()))
        equal_id = _IDS[_EQUAL_COLUMN]
        free_ids = [
            stream_id
            for stream_id in _stream_ids(scenario.parent)
            if stream_id != equal_id
        ]
        _assert_streams_are_hdr(drawn, free_ids)

    @parameterized.named_parameters(*_FAMILIES)
    def test_equal_variable_draws_nothing(self, family):
        """The EQUAL column repeats its value, and its ID moves no sample."""
        scenario, value = self._scenario(family, _IDS)
        samples = np.asarray(scenario.rvs(_hdr_params()))
        np.testing.assert_array_equal(samples[:, _EQUAL_COLUMN], np.full(_SIZE, value))
        replaced_ids = list(_IDS)
        replaced_ids[_EQUAL_COLUMN] = _REPLACED_EQUAL_ID
        replaced, _ = self._scenario(family, replaced_ids)
        np.testing.assert_array_equal(np.asarray(replaced.rvs(_hdr_params())), samples)


class IdenticalUniformsTest(parameterized.TestCase):
    """Identical uniforms give identical samples with either PRNG (FR-017)."""

    @classmethod
    def setUpClass(cls):
        """Fits each family's model and its EQUAL-conditioned scenario."""
        super().setUpClass()
        data = _data(len(_IDS))
        cls.samplers = {}
        for name, family in _FAMILIES:
            model = _fit_family(family, data, _IDS)
            scenario = _equal_condition(
                model, _IDS, _IDS[_EQUAL_COLUMN], _equal_value(model)
            )
            cls.samplers[name] = {
                "rvs": model.rvs,
                "copula_rvs": model.copula_rvs,
                "conditional_rvs": scenario.rvs,
            }

    @parameterized.named_parameters(
        ("empirical_beta_rvs", "empirical_beta", "rvs"),
        ("empirical_beta_copula_rvs", "empirical_beta", "copula_rvs"),
        ("empirical_beta_conditional_rvs", "empirical_beta", "conditional_rvs"),
        ("student_t_rvs", "student_t", "rvs"),
        ("student_t_copula_rvs", "student_t", "copula_rvs"),
        ("student_t_conditional_rvs", "student_t", "conditional_rvs"),
    )
    def test_jax_random_fed_the_hdr_uniforms_gives_the_hdr_samples(
        self, family_name, sampler_name
    ):
        """The HDR call's streams, replayed into a jax.random call: same table."""
        sampler = self.samplers[family_name][sampler_name]
        hdr_samples, streams = _sampled_with_streams(lambda: sampler(_hdr_params()))
        with _replayed_streams(streams):
            jax_samples = np.asarray(sampler(_jax_params()))
        self.assertTrue(np.all(np.isfinite(hdr_samples)))
        np.testing.assert_array_equal(jax_samples, hdr_samples)


class HdrReorderingTest(parameterized.TestCase):
    """Reordering the columns keeps every HDR stream (FR-018).

    The empirical beta joint samples are also identical with the columns
    permuted. A conditioned scenario's samples may change, so only its streams
    are compared.
    """

    @parameterized.named_parameters(
        ("two_variables_swapped", (1, 0)),
        ("three_variables_rotated", (2, 0, 1)),
    )
    def test_reordered_empirical_beta_fit_permutes_the_samples(self, permutation):
        """Same data, IDs and row stream, columns reordered: identical samples."""
        data = _data(len(permutation))
        ids = _IDS[: len(permutation)]
        model = _fit(data, ids)
        reordered = _fit(
            data[:, list(permutation)], [ids[index] for index in permutation]
        )
        for method in ("rvs", "copula_rvs"):
            with self.subTest(method=method):
                original = np.asarray(getattr(model, method)(_hdr_params()))
                moved = np.asarray(getattr(reordered, method)(_hdr_params()))
                np.testing.assert_array_equal(moved, original[:, list(permutation)])

    @parameterized.named_parameters(*_FAMILIES)
    def test_reordered_refit_keeps_the_conditioned_scenario_streams(self, family):
        """Same data, IDs and EQUAL condition, columns reordered: same streams."""
        permutation = [2, 0, 1]
        data = _data(len(_IDS))
        moved_ids = [_IDS[index] for index in permutation]
        model = _fit_family(family, data, _IDS)
        reordered = _fit_family(family, data[:, permutation], moved_ids)
        equal_id = _IDS[_EQUAL_COLUMN]
        value = _equal_value(model)
        scenario = _equal_condition(model, _IDS, equal_id, value)
        moved = _equal_condition(reordered, moved_ids, equal_id, value)
        drawn = _streams_drawn(lambda: scenario.rvs(_hdr_params()))
        _assert_streams_identical(
            _streams_drawn(lambda: moved.rvs(_hdr_params())), drawn
        )
        _assert_streams_are_hdr(drawn, drawn)


class ParameterBatchTest(parameterized.TestCase):
    """Sampling mapped over a batch of seeds or HDR coordinates (FR-016).

    The batch is the documented route: the seed and the HDR coordinates are
    leaves of the sampling parameters and ``size`` is static, so the sampler is
    mapped with ``jax.vmap`` over stacked parameters.
    """

    @classmethod
    def setUpClass(cls):
        """Fits one model of each family on the same data and IDs."""
        super().setUpClass()
        data = _data(len(_IDS))
        cls.models = {
            name: _fit_family(family, data, _IDS) for name, family in _FAMILIES
        }

    @parameterized.named_parameters(
        (f"{family_name}_{method}_{coordinate}", family_name, method, coordinate)
        for family_name, method in _FAMILY_SAMPLERS
        for coordinate in ("seed", *_HDR_COORDINATES)
    )
    def test_batch_over_one_coordinate_is_each_value_alone(
        self, family_name, method, coordinate
    ):
        """One coordinate batched, the others fixed: each slice as if alone."""
        _assert_batch_is_each_member_alone(
            self,
            getattr(self.models[family_name], method),
            [_batch_member_params(coordinate, value) for value in _BATCH_VALUES],
        )

    @parameterized.named_parameters(
        (f"{family_name}_{method}", family_name, method)
        for family_name, method in _FAMILY_SAMPLERS
    )
    def test_batch_over_every_hdr_coordinate_is_each_member_alone(
        self, family_name, method
    ):
        """Trial, entity, time and agent batched together: each slice as if alone."""
        members = [
            MetalogRandomVariableParameters(
                prng_params=HDRPRNGParameters(
                    trial=value, entity=value + 1, time=value + 2, agent=value + 3
                ),
                size=_BATCH_SIZE,
            )
            for value in _BATCH_VALUES
        ]
        _assert_batch_is_each_member_alone(
            self, getattr(self.models[family_name], method), members
        )


class WideParameterBatchTest(parameterized.TestCase):
    """Four slices of ``_SIZE`` draws, joint and conditional (FR-016).

    Plain ``jax.vmap`` gave the empirical beta samplers' kernels the shapes of
    this batch, and about 1 sample in 100 a last bit or two away from the slice
    sampled alone. The samplers map each slice through on its own.
    """

    @classmethod
    def setUpClass(cls):
        """Fits one model of each family, and conditions each."""
        super().setUpClass()
        data = _data(len(_IDS))
        models = {name: _fit_family(family, data, _IDS) for name, family in _FAMILIES}
        cls.samplers = {
            (name, method): getattr(model, method)
            for name, model in models.items()
            for method in ("rvs", "copula_rvs")
        }
        for name, model in models.items():
            scenario = _equal_condition(
                model, _IDS, _IDS[_EQUAL_COLUMN], _equal_value(model)
            )
            cls.samplers[name, "equal_rvs"] = scenario.rvs
        cls.samplers["empirical_beta", "interval_rvs"] = _interval_condition(
            models["empirical_beta"]
        ).rvs

    @parameterized.named_parameters(
        (f"{family_name}_{sampler}_{coordinate}", family_name, sampler, coordinate)
        for family_name, sampler in (
            *_FAMILY_SAMPLERS,
            ("empirical_beta", "equal_rvs"),
            ("empirical_beta", "interval_rvs"),
            ("student_t", "equal_rvs"),
        )
        for coordinate in ("seed", "trial")
    )
    def test_batch_of_four_is_each_value_alone(self, family_name, sampler, coordinate):
        """A seed or an HDR trial batched four wide: each slice as if alone."""
        _assert_batch_is_each_member_alone(
            self,
            self.samplers[family_name, sampler],
            [
                _batch_member_params(coordinate, value, size=_SIZE)
                for value in _WIDE_BATCH_VALUES
            ],
        )


class PlainJitSamplingTest(parameterized.TestCase):
    """The samplers under a caller's plain ``jax.jit``, the model closed over.

    The model's fits are known when the call is traced, so the marginals'
    feasibility check runs then, and the jitted sampler needs no
    ``checkify.checkify``.
    """

    @classmethod
    def setUpClass(cls):
        """Fits one model of each family, and conditions each."""
        super().setUpClass()
        data = _data(len(_IDS))
        models = {name: _fit_family(family, data, _IDS) for name, family in _FAMILIES}
        cls.samplers = {
            (name, method): getattr(model, method)
            for name, model in models.items()
            for method in ("rvs", "copula_rvs")
        }
        for name, model in models.items():
            scenario = _equal_condition(
                model, _IDS, _IDS[_EQUAL_COLUMN], _equal_value(model)
            )
            cls.samplers[name, "equal_rvs"] = scenario.rvs

    @parameterized.named_parameters(
        (f"{family_name}_{sampler}", family_name, sampler)
        for family_name, _ in _FAMILIES
        for sampler in ("rvs", "copula_rvs", "equal_rvs")
    )
    def test_jit_is_identical_to_eager(self, family_name, sampler):
        """jax.jit of the bound sampler gives the eager samples."""
        sample = self.samplers[family_name, sampler]
        params = _batch_member_params("seed", _SAMPLE_SEED)
        np.testing.assert_array_equal(jax.jit(sample)(params), sample(params))

    @parameterized.named_parameters(
        (f"{family_name}_{sampler}", family_name, sampler)
        for family_name, _ in _FAMILIES
        for sampler in ("rvs", "equal_rvs")
    )
    def test_jit_of_vmap_over_seeds_is_each_seed_alone(self, family_name, sampler):
        """jax.jit of jax.vmap over seeds: each slice as its seed alone."""
        sample = self.samplers[family_name, sampler]
        members = [_batch_member_params("seed", value) for value in _BATCH_VALUES]
        mapped = np.asarray(jax.jit(jax.vmap(sample))(_stacked(members)))
        self.assertEqual(mapped.shape, (len(members), _BATCH_SIZE, len(_IDS)))
        for index, member in enumerate(members):
            with self.subTest(member=index):
                np.testing.assert_array_equal(mapped[index], sample(member))


class SampleDerivativeTest(parameterized.TestCase):
    """Samples are differentiable through a marginal's coefficients.

    The first coefficient of an unbounded metalog is its location, so each
    sample of that variable moves one for one with it, and the sum of the
    column's ``_BATCH_SIZE`` samples has derivative ``_BATCH_SIZE``.
    """

    @classmethod
    def setUpClass(cls):
        """Fits one model of each family on the same data and IDs."""
        super().setUpClass()
        data = _data(len(_IDS))
        cls.models = {
            name: _fit_family(family, data, _IDS) for name, family in _FAMILIES
        }

    @parameterized.named_parameters(*((name, name) for name, _ in _FAMILIES))
    def test_reverse_and_forward_mode_agree_on_the_location(self, family_name):
        """Both modes give the location's derivative, one per sample."""
        model = self.models[family_name]
        coefficients = model.marginals[0].a
        total = functools.partial(_first_column_sum, model)
        reverse = np.asarray(jax.grad(total)(coefficients))
        forward = np.asarray(jax.jacfwd(total)(coefficients))
        np.testing.assert_allclose(reverse[0], _BATCH_SIZE, rtol=1e-12)
        np.testing.assert_allclose(forward, reverse, rtol=1e-9)


if __name__ == "__main__":
    absltest.main()
