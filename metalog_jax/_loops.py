# Copyright: Travis Jefferies 2026
"""The loop that the iterative solvers share.

``jax.vmap`` of ``jax.lax.while_loop`` gives the loop one condition per member of the
batch, and ``checkify`` refuses such a loop. ``while_loop`` gives the same results with
one condition for the whole batch, so a vectorized solver also works in a checked,
compiled call.

Neither the condition nor the body of the loop may hold a value check; see
``while_loop`` for the reason.

Functions:
    while_loop: jax.lax.while_loop that checkify also accepts under jax.vmap.
    _any_member: Whether any member of the batch goes on (private).
    _any_member_batched: The batching rule of _any_member (private).

See Also:
    metalog_jax.regression.lasso: The Lasso solver, which iterates to convergence.
    metalog_jax.feasibility.a_star: The Feasible solver, which iterates to convergence.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap


@custom_vmap
def _any_member(go: jax.Array) -> jax.Array:
    """Return whether any member of the batch goes on.

    Outside ``jax.vmap`` there is one member, so this is its own answer. Under
    ``jax.vmap``, ``_any_member_batched`` replaces it.

    Args:
        go: Whether this member goes on, a boolean scalar.

    Returns:
        jax.Array: Whether any member goes on, a boolean scalar without a batch axis.
    """
    return go


@_any_member.def_vmap
def _any_member_batched(
    axis_size: int, in_batched: list[bool], go: jax.Array
) -> tuple[jax.Array, bool]:
    """Batch ``_any_member``: one answer for the whole batch.

    The answer goes through ``_any_member`` again, so under nested ``jax.vmap`` each
    level reduces over its own axis.

    Args:
        axis_size: The size of the batch.
        in_batched: Whether go is batched. It always is: JAX doesn't call the rule
            when its only argument is unbatched.
        go: Whether each member goes on, batched on the leading axis.

    Returns:
        tuple[jax.Array, bool]: Whether any member goes on, and False, because that
        answer has no batch axis.
    """
    return _any_member(jnp.any(go, axis=0)), False


def while_loop[State](
    cond: Callable[[State], jax.Array],
    body: Callable[[State], State],
    init: State,
) -> State:
    """Run ``body`` while ``cond`` holds, as ``jax.lax.while_loop`` does.

    Under ``jax.vmap`` the loop goes on while any member of the batch does. A member
    whose own condition is false keeps its whole state, so its result doesn't depend on
    how long the others take.

    Neither ``cond`` nor ``body`` may hold a value check, such as ``checkify.check``. A
    finished member still runs the body, and its result is thrown away, but a check
    there would still report: the batch could get an error that the member alone never
    gives. Put checks before or after the loop.

    Args:
        cond: Whether the loop goes on from a state, as a boolean scalar. It runs twice
            per turn, for the batch and for the member, so it must be cheap.
        body: The next state. It must return the structure, shapes and types it is
            given; anything else raises when the loop is traced.
        init: The state to start from, a pytree of arrays.

    Returns:
        State: The first state for which cond is false.
    """

    def advance(state: State) -> State:
        go = cond(state)

        def keep_if_finished(new: jax.Array, old: jax.Array) -> jax.Array:
            # Not jnp.where, which would broadcast or promote a wrong shape or type
            return jax.lax.select(go, new, old)

        return jax.tree.map(keep_if_finished, body(state), state)

    return jax.lax.while_loop(lambda state: _any_member(cond(state)), advance, init)
