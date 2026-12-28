# Copyright: Travis Jefferies 2026
"""Tests of the loop that the Lasso and Feasible solvers share.

The loop must give what jax.lax.while_loop gives, alone and under jax.vmap, and also
work in a checked call, where JAX's own loop can't be vectorized. It is safe only for
loops that hold no value check, so the last tests look for one in both solvers.
"""

from collections.abc import Callable, Iterator
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from jax.extend.core import Jaxpr, jaxprs_in_params

from metalog_jax._loops import while_loop
from metalog_jax.feasibility import best_feasible_fit
from metalog_jax.regression.lasso import fit_lasso
from tests.integration.checked_calls import checked, message_of

jax.config.update("jax_enable_x64", True)

# The two loops compile separately, and another CPU may round them differently. The test
# loop takes at most 12 turns of a few operations, none of which cancels, so rounding
# moves a value by about 1e-14 of itself at most. On an Apple M3 both gave the same bits.
_RELATIVE = 1e-12

# Every loop here stops at this many turns, so that a wrong helper that accepts what it
# should reject fails a test and doesn't hang it. The main one also stops once no entry
# is above the threshold.
_TURN_LIMIT = 12
_SMALL = 0.15

# Members that need no turn, a few turns, more turns, and more than the limit allows
_STARTS = jnp.array([[0.1, 0.05], [1.0, 0.3], [2.0, 4.0], [5.0, 0.2]])
_RATES = jnp.array([0.5, 0.5, 0.9, 2.0])
_TURNS = [0, 2, 5, _TURN_LIMIT]


class _State(NamedTuple):
    """A loop state with a floating-point, an integer and a boolean part."""

    value: jax.Array
    turns: jax.Array
    small: jax.Array


def _shrink(loop: Callable, start: jax.Array, rate: jax.Array) -> _State:
    """Shrink a vector until it is small, with the given while_loop.

    The body would go on changing a finished member, and the loop closes over the rate,
    as the solvers' loops close over their data.
    """

    def is_small(value):
        return jnp.max(value) <= _SMALL

    def keep_going(state):
        return ~state.small & (state.turns < _TURN_LIMIT)

    def turn(state):
        value = rate * state.value / (1.0 + state.value)
        return _State(value, state.turns + 1, is_small(value))

    return loop(keep_going, turn, _State(start, jnp.array(0), is_small(start)))


def _unchanged(value: jax.Array) -> jax.Array:
    """The value itself."""
    return value


def _repeat(
    loop: Callable,
    in_body: Callable,
    start: jax.Array,
    in_cond: Callable = _unchanged,
) -> jax.Array:
    """Apply a function in a loop's body until the turn limit, and one in its cond."""

    def keep_going(state):
        value, turns = state
        return jnp.all(jnp.isfinite(in_cond(value))) & (turns < _TURN_LIMIT)

    def turn(state):
        value, turns = state
        return in_body(value), turns + 1

    return loop(keep_going, turn, (start, jnp.array(0)))[0]


def _alone(function: Callable) -> Callable:
    """The function for one start and one rate."""
    return function


def _batch(function: Callable) -> Callable:
    """The function for a batch of starts, each with its own rate."""
    return jax.vmap(function)


def _nested(function: Callable) -> Callable:
    """The function for every rate with every start, so each level batches one input."""
    return jax.vmap(jax.vmap(function, in_axes=(0, None)), in_axes=(None, 0))


_CASES = (
    {
        "testcase_name": "alone",
        "vectorize": _alone,
        "start": _STARTS[2],
        "rate": _RATES[2],
        "turns": _TURNS[2],
    },
    {
        "testcase_name": "alone_with_no_turn_needed",
        "vectorize": _alone,
        "start": _STARTS[0],
        "rate": _RATES[0],
        "turns": 0,
    },
    {
        "testcase_name": "batch_that_finishes_at_different_times",
        "vectorize": _batch,
        "start": _STARTS,
        "rate": _RATES,
        "turns": _TURNS,
    },
    {
        "testcase_name": "batch_with_no_turn_needed",
        "vectorize": _batch,
        "start": _STARTS[:1] * jnp.array([[1.0], [0.5]]),
        "rate": _RATES[:2],
        "turns": [0, 0],
    },
    {
        "testcase_name": "nested_batches",
        "vectorize": _nested,
        "start": _STARTS,
        "rate": _RATES[1:],
        "turns": [[0, 2, 2, 2], [0, 4, 5, 5], [0, 12, 12, 12]],
    },
)


def _assert_same(result: Any, expected: Any) -> None:
    """Assert equal types and values, up to rounding for floating-point values."""
    jax.tree.map(_assert_same_array, result, expected)


def _assert_same_array(result: jax.Array, expected: jax.Array) -> None:
    """Assert that two arrays of a state or a derivative are the same."""
    assert result.dtype == expected.dtype
    is_float = jnp.issubdtype(expected.dtype, jnp.floating)
    np.testing.assert_allclose(
        result, expected, rtol=_RELATIVE if is_float else 0, atol=0, strict=True
    )


class WhileLoopTest(parameterized.TestCase):
    """The helper against jax.lax.while_loop."""

    @parameterized.named_parameters(*_CASES)
    def test_gives_what_the_loop_of_jax_gives(self, vectorize, start, rate, turns):
        """Every member stops after its own number of turns, with the same state."""
        ours, expected = (
            jax.jit(vectorize(lambda s, r, loop=loop: _shrink(loop, s, r)))(start, rate)
            for loop in (while_loop, jax.lax.while_loop)
        )
        np.testing.assert_array_equal(expected.turns, turns)
        _assert_same(ours, expected)

    @parameterized.named_parameters(*_CASES)
    def test_works_in_a_checked_call(self, vectorize, start, rate, turns):
        """Checkify accepts the loop, vectorized too, and the state is the same."""
        error, ours = checked(vectorize(lambda s, r: _shrink(while_loop, s, r)))(
            start, rate
        )
        self.assertIsNone(message_of(error))
        np.testing.assert_array_equal(ours.turns, turns)
        expected = vectorize(lambda s, r: _shrink(jax.lax.while_loop, s, r))(
            start, rate
        )
        _assert_same(ours, expected)

    @parameterized.named_parameters(
        ("alone", lambda f: jax.jacfwd(f, (0, 1)), _STARTS[2], _RATES[2]),
        ("of_a_batch", lambda f: jax.jacfwd(_batch(f), (0, 1)), _STARTS, _RATES),
        ("in_a_batch", lambda f: _batch(jax.jacfwd(f, (0, 1))), _STARTS, _RATES),
        ("of_nested", lambda f: jax.jacfwd(_nested(f), (0, 1)), _STARTS, _RATES),
    )
    def test_forward_derivatives(self, differentiate, start, rate):
        """The derivatives in the initial state and in a closed-over value agree."""
        ours, expected = (
            jax.jit(differentiate(lambda s, r, loop=loop: _shrink(loop, s, r).value))(
                start, rate
            )
            for loop in (while_loop, jax.lax.while_loop)
        )
        self.assertTrue(all(np.any(np.asarray(d)) for d in expected))
        _assert_same(ours, expected)

    @parameterized.named_parameters(
        ("alone", _alone, _STARTS[2], _RATES[2]),
        ("batch", _batch, _STARTS, _RATES),
    )
    def test_reverse_mode_raises_a_clear_message(self, vectorize, start, rate):
        """The error names reverse-mode differentiation, whatever else JAX says."""
        shrink = vectorize(lambda s, r: _shrink(while_loop, s, r).value)
        with self.assertRaisesRegex(ValueError, "(?i)reverse-mode differentiation"):
            jax.grad(lambda s: jnp.sum(shrink(s, rate)))(start)

    @parameterized.named_parameters(
        # Each would become the state's shape or type by broadcasting or promotion
        ("shape", jnp.max),
        ("type", lambda value: value.astype(jnp.float32)),
    )
    def test_a_body_that_returns_another(self, change):
        """The loop raises, as JAX's does, and doesn't convert the new state."""
        for loop in (while_loop, jax.lax.while_loop):
            with self.subTest(loop=loop.__module__), self.assertRaises(TypeError):
                _repeat(loop, change, _STARTS[1])


def _equations(jaxpr: Jaxpr, in_loop: bool = False) -> Iterator[tuple[str, bool]]:
    """Every operation's name and whether a while loop holds it, at any depth."""
    for equation in jaxpr.eqns:
        name = equation.primitive.name
        yield name, in_loop
        for inner in jaxprs_in_params(equation.params):
            yield from _equations(inner, in_loop or name == "while")


def _checks_in_loops(function: Callable, *args: Any) -> int:
    """How many value checks the while loops of a function hold.

    Raises:
        ValueError: If the function has no while loop, so that nothing was looked at.
    """
    equations = list(_equations(jax.make_jaxpr(function)(*args)))
    if ("while", False) not in equations:
        raise ValueError("the function has no while loop")
    return equations.count(("check", True))


def _check_not_negative(value: jax.Array) -> jax.Array:
    """The value, after a check on it."""
    checkify.check(jnp.all(value >= 0), "negative")
    return value


def _in_scan(value: jax.Array) -> jax.Array:
    """The check in a scan."""
    return jax.lax.scan(lambda v, _: (_check_not_negative(v), None), value, length=2)[0]


def _in_branch(value: jax.Array) -> jax.Array:
    """The check in one branch of a cond."""
    return jax.lax.cond(value[0] > 1, _check_not_negative, _unchanged, value)


def _in_inner_loop(value: jax.Array) -> jax.Array:
    """The check in another while loop."""
    return _repeat(jax.lax.while_loop, _check_not_negative, value)


def _in_custom_vmap(value: jax.Array) -> jax.Array:
    """The check in a function with its own batching rule."""
    function = jax.custom_batching.custom_vmap(_check_not_negative)
    # JAX looks the rule up even for a call that isn't vectorized
    function.def_vmap(lambda _size, in_batched, v: (v, in_batched[0]))
    return function(value)


def _in_custom_jvp(value: jax.Array) -> jax.Array:
    """The check in a function with its own forward derivative."""
    function = jax.custom_jvp(_check_not_negative)
    function.defjvp(lambda primals, tangents: (primals[0], tangents[0]))
    return function(value)


class NoCheckInLoopsTest(parameterized.TestCase):
    """The solvers' loops hold no value check, which could report a false error.

    A finished member of a batch still runs the loop's body, and its result is thrown
    away, but a check in the body would still report it.
    """

    def test_fit_lasso(self):
        """A check in the Lasso solver's loop would fail here."""
        X = jnp.stack([jnp.ones(5), jnp.arange(5.0)], axis=1)
        self.assertEqual(_checks_in_loops(fit_lasso, X, jnp.arange(5.0) ** 2), 0)

    def test_best_feasible_fit(self):
        """A check in the Feasible solver's loop would fail here."""
        y = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
        found = _checks_in_loops(lambda x: best_feasible_fit(x, y, 4), jnp.arange(5.0))
        self.assertEqual(found, 0)

    @parameterized.named_parameters(
        ("directly", _check_not_negative),
        ("in_jit", jax.jit(_check_not_negative)),
        ("in_scan", _in_scan),
        ("in_branch", _in_branch),
        ("in_inner_loop", _in_inner_loop),
        ("in_custom_vmap", _in_custom_vmap),
        ("in_custom_jvp", _in_custom_jvp),
    )
    def test_finds_a_planted_check(self, planted):
        """The walk finds a check at any depth, in the cond and in the body."""
        for loop in (while_loop, jax.lax.while_loop):
            for place in ("in_cond", "in_body"):
                with self.subTest(loop=loop.__module__, place=place):
                    parts = {"in_body": _unchanged, place: planted}
                    function = jax.jit(
                        partial(_repeat, loop, start=_STARTS[1], **parts)
                    )
                    self.assertGreater(_checks_in_loops(function), 0)

    def test_allows_a_check_outside_the_loop(self):
        """A check before or after a loop is where checks belong."""

        def run(start):
            value = _repeat(while_loop, _unchanged, _check_not_negative(start))
            return _check_not_negative(value)

        found = _checks_in_loops(run, _STARTS[1])
        self.assertEqual(found, 0)


if __name__ == "__main__":
    absltest.main()
