# Copyright: Travis Jefferies 2026
"""Test-only recorder of the uniform streams the copula samplers draw.

A stream isn't an output, so the sampling tests observe it through the private
uniform provider, ``_stream_uniforms(prng_params, stream_ids, size)``, which
returns a (size, k) array whose column k is the clamped stream of
``stream_ids[k]``. The helpers here replace that provider wherever a family
module holds it:

- ``patched_provider(wrap)``: the provider replaced by ``wrap(provider)``.
- ``recorded_streams()``: the provider wrapped so every call records its
  streams, keyed by ID.
- ``sampled_with_streams(streams, sample)``: one sampling call's samples and the
  streams it draws, read from a recording.

The unit sampling tests and the property tests share them. Nothing in
``metalog_jax/`` may import this module.
"""

import contextlib
import importlib
from unittest import mock

import jax
import numpy as np

# The modules that may hold the uniform provider under its own name
_PROVIDER_MODULES = ("base", "empirical_beta", "student_t")


@contextlib.contextmanager
def patched_provider(wrap):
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
        for name in _PROVIDER_MODULES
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
def recorded_streams():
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

    with patched_provider(recording):
        yield streams


def sampled_with_streams(streams, sample):
    """One sampling call's samples and the streams it draws.

    Args:
        streams: The dict ``recorded_streams`` yielded; emptied first.
        sample: A function of no arguments that samples.

    Returns:
        tuple[np.ndarray, dict[int, np.ndarray]]: The samples, and each drawn
        stream's (size,) uniforms by ID.
    """
    streams.clear()
    samples = np.asarray(jax.block_until_ready(sample()))
    jax.effects_barrier()
    return samples, dict(streams)
