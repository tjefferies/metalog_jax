"""One benchmark measurement, run in its own process by run.py.

Usage: python -m benchmarks.gpu.measure '<spec as JSON>'

Prints the measurement as one line, ``RESULT <json>``. A fresh process per
measurement means its peak memory starts from zero, and running out of memory ends
only that measurement. Data are drawn on the device and excluded from the timings;
compilation is timed separately from the steady state.
"""

import contextlib
import functools
import io
import json
import resource
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify
from jax.typing import ArrayLike

from benchmarks.gpu.common import RESULT_PREFIX, to_json, utc_now
from benchmarks.gpu.data import correlated, quantiles
from metalog_jax.base import (
    MetalogBase,
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.enums import ConditionMode, CopulaFamily
from metalog_jax.copula.fit import fit_copula
from metalog_jax.copula.student_t import StudentTMetalogCopula
from metalog_jax.grid_search import fit_grid
from metalog_jax.metalog import fit
from metalog_jax.utils import (
    DEFAULT_Y,
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
)

# Uniforms for sampling stay this far inside (0, 1), where ppf is finite
_UNIFORM_MARGIN = 1e-12
# The copula phase's streams of benchmarks.gpu.data.correlated: the data a model is
# fitted to, and the points it's evaluated at
_FIT_STREAM, _QUERY_STREAM = 0, 1
# A batch's dataset b is drawn from stream _BATCH_STREAM + b, so each dataset of a
# batch has its own stream, apart from the two above
_BATCH_STREAM = 2
# The conditional lines' scenario: variable 0 EQUAL at this quantile of its marginal,
# variable 1 in the INTERVAL above this one, and the rest FREE (research.md R18)
_EQUAL_PROBABILITY, _INTERVAL_PROBABILITY = 0.5, 0.9
# Each family's bound variables, from variable 0 on: the mode and the quantile of the
# marginal its lower end is at. The Student-t takes no INTERVAL (research.md R18).
_BOUND_VARIABLES = {
    CopulaFamily.EMPIRICAL_BETA: (
        (ConditionMode.EQUAL, _EQUAL_PROBABILITY),
        (ConditionMode.INTERVAL, _INTERVAL_PROBABILITY),
    ),
    CopulaFamily.STUDENT_T: ((ConditionMode.EQUAL, _EQUAL_PROBABILITY),),
}
# The Student-t joint CDF's accuracy target: the largest error estimate a point may
# have (spec.md FR-024)
_CDF_ERROR_TOLERANCE = 1e-4


class CompileClock:
    """Seconds JAX spends tracing and compiling, summed from jax.monitoring events."""

    def __init__(self):
        """Start listening for compilation events."""
        self.seconds = 0.0
        jax.monitoring.register_event_duration_secs_listener(self._on_event)

    def _on_event(self, event: str, duration: float, **_kwargs) -> None:
        """Add a compilation event's duration."""
        if event.startswith("/jax/core/compile/"):
            self.seconds += duration


def host_peak_bytes() -> int:
    """This process's peak resident memory, in bytes on every platform."""
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # bytes on macOS


def device_memory() -> dict:
    """Peak and limit of the default device's memory; None on the CPU."""
    stats = jax.devices()[0].memory_stats() or {}
    return {
        "peak_gpu_bytes": stats.get("peak_bytes_in_use"),
        "bytes_limit": stats.get("bytes_limit"),
    }


def parameters(plan: dict, method: str, num_terms: int) -> MetalogParameters:
    """The benchmark's MetalogParameters for a fit method and term count."""
    return MetalogParameters(
        boundedness=MetalogBoundedness[plan["data"]["boundedness"]],
        lower_bound=plan["data"]["lower_bound"],
        upper_bound=0.0,
        method=MetalogFitMethod.Feasible
        if method == "feasible"
        else MetalogFitMethod.OLS,
        num_terms=num_terms,
    )


def timed(run, repetitions: int, budget_s: float, clock: CompileClock) -> tuple:
    """Time a first call, then up to ``repetitions`` steady-state calls.

    Steady-state calls stop early once another would pass ``budget_s``, but at least
    one runs. The steady time is the fastest, with the compilation it included.

    Args:
        run: A function that runs the work and blocks until it's done.
        repetitions: The most steady-state calls.
        budget_s: Seconds for the steady-state calls.
        clock: The process's compilation clock.

    Returns:
        tuple: The first call's result, and the timings.
    """
    compiled, start = clock.seconds, time.perf_counter()
    result = run()
    first_s, first_compile_s = time.perf_counter() - start, clock.seconds - compiled
    steady, steady_compile = [], []
    started = time.perf_counter()
    while len(steady) < repetitions:
        if steady and time.perf_counter() - started + min(steady) > budget_s:
            break
        compiled, start = clock.seconds, time.perf_counter()
        run()
        steady.append(time.perf_counter() - start)
        steady_compile.append(clock.seconds - compiled)
    best = int(np.argmin(steady))
    return result, {
        "first_s": first_s,
        "first_compile_s": first_compile_s,
        "steady_s": steady[best],
        "steady_compile_s": steady_compile[best],
        "repetitions": len(steady),
    }


def iteration_stats(iterations) -> dict:
    """Mean, maximum and histogram of a Feasible grid's exchange iterations."""
    if iterations is None:
        return {}
    it = np.asarray(iterations).reshape(-1)
    return {
        "iterations_mean": float(it.mean()),
        "iterations_max": int(it.max()),
        "iterations_histogram": np.bincount(it).tolist(),
    }


def draw(plan: dict, start: int, count: int) -> tuple[jax.Array, jax.Array, float]:
    """Draw datasets on the device; return them, their levels and the seconds taken."""
    began = time.perf_counter()
    x = quantiles(plan["seed"], start, count, plan["data"]["samples_per_dataset"])
    y = jnp.broadcast_to(DEFAULT_Y, x.shape)
    jax.block_until_ready((x, y))
    return x, y, time.perf_counter() - began


def measure_check(spec: dict, plan: dict, clock: CompileClock) -> dict:
    """Check the backend, the device kind and float64; record JAX's environment."""
    del plan, clock
    info = io.StringIO()
    with contextlib.redirect_stdout(info):
        jax.print_environment_info()
    device = jax.devices()[0]
    problems = []
    if jax.default_backend() != spec["backend"]:
        problems.append(
            f"the backend is {jax.default_backend()}, not {spec['backend']}"
        )
    if spec.get("device_kind") and device.device_kind != spec["device_kind"]:
        problems.append(
            f"the device is {device.device_kind}, not {spec['device_kind']}"
        )
    if not jax.config.jax_enable_x64:
        problems.append("float64 is off")
    return {
        "status": "failed" if problems else "ok",
        "reason": "; ".join(problems) or None,
        "backend": jax.default_backend(),
        "devices": [f"{d.platform}:{d.id} {d.device_kind}" for d in jax.devices()],
        "device_kind": device.device_kind,
        "x64": bool(jax.config.jax_enable_x64),
        "jax_environment_info": info.getvalue(),
    }


def measure_correctness(spec: dict, plan: dict, clock: CompileClock) -> dict:
    """Fit the same datasets on the default device and on the CPU, and compare."""
    del clock
    x, y, _ = draw(plan, 0, spec["N"])
    cpu = jax.devices("cpu")[0]
    methods = {}
    for method in spec["methods"]:
        params = parameters(plan, method, spec["K"])
        device_fit = fit_grid(x, y, params)
        with jax.default_device(cpu):
            cpu_fit = fit_grid(jax.device_put(x, cpu), jax.device_put(y, cpu), params)
        a, b = np.asarray(device_fit.metalog.a), np.asarray(cpu_fit.metalog.a)
        scale = np.max(np.abs(b), axis=1)
        methods[method] = {
            "max_relative_coefficient_difference": float(
                np.max(np.max(np.abs(a - b), axis=1) / scale)
            ),
            "max_ks_difference": float(
                np.max(
                    np.abs(np.asarray(device_fit.ks_dist) - np.asarray(cpu_fit.ks_dist))
                )
            ),
            "feasible_masks_agree": bool(
                np.array_equal(device_fit.feasible, cpu_fit.feasible)
            ),
        }
    return {"N": spec["N"], "K": spec["K"], "methods": methods}


def measure_fit(spec: dict, plan: dict, clock: CompileClock) -> dict:
    """Time one fit_grid call on a single batch, optionally over several term counts."""
    n, k, num_terms = spec["N"], spec["K"], spec.get("num_terms")
    x, y, generate_s = draw(plan, 0, n)
    params = parameters(plan, spec["method"], k)

    def run():
        return jax.block_until_ready(fit_grid(x, y, params, num_terms=num_terms))

    result, timing = timed(run, plan["repetitions"], plan["repetition_budget_s"], clock)
    if num_terms:
        mode = f"{spec['method']}_terms"
    else:
        mode = "feasible" if spec["method"] == "feasible" else "ols_grid"
    return {
        "mode": mode,
        "N": n,
        "K": k,
        "num_terms": num_terms,
        **timing,
        "per_dataset_ms": 1e3 * timing["steady_s"] / n,
        "generate_s": generate_s,
        "feasible_fraction": float(np.mean(np.asarray(result.feasible))),
        **iteration_stats(result.iterations),
    }


def measure_chunked(spec: dict, plan: dict, clock: CompileClock) -> dict:
    """Fit up to N datasets in chunks of one size, each a fit_grid call.

    Stops starting chunks once another wouldn't finish within ``spec["time_s"]``, if
    given, and reports the chunks it fitted, so that running out of time doesn't lose
    the measurement.
    """
    total, chunk, k = spec["N"], spec["chunk"], spec["K"]
    params = parameters(plan, spec["method"], k)
    budget = spec.get("time_s", float("inf"))
    fit_s = compile_s = generate_s = slowest = 0.0
    feasible, iterations = [], []
    began = time.perf_counter()
    for i in range(total // chunk):
        if feasible and time.perf_counter() - began + slowest > budget:
            break
        x, y, seconds = draw(plan, i * chunk, chunk)
        generate_s += seconds
        compiled, start = clock.seconds, time.perf_counter()
        result = jax.block_until_ready(fit_grid(x, y, params))
        elapsed = time.perf_counter() - start
        fit_s, slowest = fit_s + elapsed, max(slowest, elapsed)
        compile_s += clock.seconds - compiled
        feasible.append(np.asarray(result.feasible))
        if result.iterations is not None:
            iterations.append(np.asarray(result.iterations))
    fitted = len(feasible) * chunk
    excluding = fit_s - compile_s
    return {
        "mode": f"{'feasible' if spec['method'] == 'feasible' else 'ols'}_chunked",
        "N": fitted,
        "planned_N": total,
        "chunk": chunk,
        "K": k,
        "fit_s": fit_s,
        "compile_s": compile_s,
        "fit_s_excl_compile": excluding,
        "per_dataset_ms": 1e3 * excluding / fitted,
        "generate_s": generate_s,
        "feasible_fraction": float(np.mean(np.concatenate(feasible))),
        **iteration_stats(np.concatenate(iterations) if iterations else None),
    }


def _model(plan: dict):
    """A 10-term Feasible fit of the first dataset, to sample from."""
    x, _, _ = draw(plan, 0, 1)
    data = MetalogInputData.from_values(x[0], DEFAULT_Y, precomputed_quantiles=True)
    return fit(data, parameters(plan, "feasible", plan["num_terms"]))


def measure_sampling(spec: dict, plan: dict, clock: CompileClock) -> dict:
    """Time drawing or evaluating N points of one fitted metalog."""
    kind, n = spec["sampling"], spec["N"]
    model = _model(plan)
    u = jax.random.uniform(
        jax.random.key(plan["seed"]),
        (n,),
        dtype=jnp.float64,
        minval=_UNIFORM_MARGIN,
        maxval=1 - _UNIFORM_MARGIN,
    )
    if kind in ("rvs_jax", "rvs_hdr"):
        prng = (
            JaxUniformDistributionParameters(seed=plan["seed"])
            if kind == "rvs_jax"
            else HDRPRNGParameters()
        )
        rv = MetalogRandomVariableParameters(prng_params=prng, size=n, max_draws=n)

        def run():
            return jax.block_until_ready(model.rvs(rv))

    else:
        functions = {
            "ppf_jit": lambda m, v: m.ppf(v),
            "cdf": lambda m, v: m.cdf(v),
            "pdf_cdf": lambda m, v: m.pdf(m.cdf(v)),
        }
        jitted = jax.jit(checkify.checkify(functions[kind]))
        arg = u if kind == "ppf_jit" else jax.block_until_ready(model.ppf(u))

        def run():
            err, value = jitted(model, arg)
            err.throw()
            return jax.block_until_ready(value)

    _, timing = timed(run, spec.get("repetitions", 3), spec.get("budget_s", 30), clock)
    return {
        "mode": kind,
        "N": n,
        **timing,
        "points_per_s": n / timing["steady_s"],
        "ns_per_point": 1e9 * timing["steady_s"] / n,
    }


def _copula_marginal(num_terms: int) -> MetalogParameters:
    """The marginal entry of every copula column: unbounded, Feasible, num_terms."""
    return MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        lower_bound=0.0,
        upper_bound=0.0,
        method=MetalogFitMethod.Feasible,
        num_terms=num_terms,
    )


def copula_condition(
    marginals: list[MetalogBase], *, family: CopulaFamily
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The scenario the conditional lines condition on, as ``condition``'s arguments.

    For the empirical beta copula, variable 0 is ``EQUAL`` to its marginal's median,
    variable 1 is in the ``INTERVAL`` from its marginal's 90th percentile to +inf,
    and every other variable is ``FREE``; at d = 2 no variable is ``FREE``. The
    Student-t copula rejects intervals, so for it variable 0 is ``EQUAL`` to its
    marginal's median and every other variable is ``FREE``.

    Args:
        marginals: The model's d fitted marginals, d >= 2.
        family: The model's family.

    Returns:
        tuple: The (d,) modes, lower ends and upper ends.
    """
    bound = _BOUND_VARIABLES[family]
    free = len(marginals) - len(bound)
    modes = [mode for mode, _ in bound] + [ConditionMode.FREE] * free
    lower = jnp.concatenate(
        [
            jnp.stack(
                [
                    marginal.ppf(jnp.asarray(probability))
                    for marginal, (_, probability) in zip(
                        marginals, bound, strict=False
                    )
                ]
            ),
            jnp.full(free, -jnp.inf),
        ]
    )
    upper = jnp.full(len(marginals), jnp.inf)
    return jnp.asarray([int(mode) for mode in modes]), lower, upper


def _condition(model: MetalogCopula, modes, lower, upper):
    """Condition a model: the call the ``condition`` line times."""
    return model.condition(modes, lower, upper)


def _query_points(spec: dict, plan: dict) -> jax.Array:
    """A second sample from the data's distribution, ``points`` rows of it."""
    return correlated(
        plan["seed"], _QUERY_STREAM, spec["points"], spec["D"], spec["correlation"]
    )


def _probabilities(spec: dict, plan: dict) -> jax.Array:
    """A (points, d) array of uniforms in (0, 1), for the conditional quantiles."""
    return jax.random.uniform(
        jax.random.fold_in(jax.random.key(plan["seed"]), _QUERY_STREAM),
        (spec["points"], spec["D"]),
        dtype=jnp.float64,
        minval=_UNIFORM_MARGIN,
        maxval=1 - _UNIFORM_MARGIN,
    )


def _sampling(spec: dict, plan: dict) -> MetalogRandomVariableParameters:
    """Parameters for ``points`` draws from the plan's seed."""
    prng = JaxUniformDistributionParameters(seed=plan["seed"])
    return MetalogRandomVariableParameters(prng_params=prng, size=spec["points"])


def _prepare_condition(model: MetalogCopula, spec: dict, plan: dict):
    """``condition`` jitted inside checkify, so that it compiles once."""
    del spec, plan
    jitted = jax.jit(checkify.checkify(_condition))
    arguments = copula_condition(model.marginals, family=model.family)

    def condition_once():
        err, scenario = jitted(model, *arguments)
        err.throw()
        return scenario

    return condition_once, arguments


def _prepare_rvs(model: MetalogCopula, spec: dict, plan: dict):
    """The model's ``rvs`` of ``points`` draws."""
    rv = _sampling(spec, plan)
    return lambda: model.rvs(rv), ()


def _prepare_logpdf(model: MetalogCopula, spec: dict, plan: dict):
    """The model's ``logpdf`` at ``points`` values."""
    x = _query_points(spec, plan)
    return lambda: model.logpdf(x), x


def _prepare_cdf(model: MetalogCopula, spec: dict, plan: dict):
    """The model's ``cdf`` at ``points`` values."""
    x = _query_points(spec, plan)
    return lambda: model.cdf(x), x


def _prepare_conditional_rvs(model: MetalogCopula, spec: dict, plan: dict):
    """The scenario's ``rvs`` of ``points`` draws."""
    scenario = model.condition(*copula_condition(model.marginals, family=model.family))
    rv = _sampling(spec, plan)
    return lambda: scenario.rvs(rv), scenario


def _prepare_conditional_ppf(model: MetalogCopula, spec: dict, plan: dict):
    """The scenario's ``ppf`` on a (``points``, d) array of probabilities."""
    scenario = model.condition(*copula_condition(model.marginals, family=model.family))
    p = _probabilities(spec, plan)
    return lambda: scenario.ppf(p), (scenario, p)


def cdf_error_summary(error: ArrayLike) -> dict:
    """What a record keeps of a joint CDF's error estimates.

    A NaN among the estimates is the largest, and isn't within the tolerance.

    Args:
        error: The points' error estimates, as ``cdf_with_error`` returns them.

    Returns:
        dict: ``max_error_estimate``, the largest; ``error_tolerance``, the accuracy
        target; and ``error_within_tolerance``, whether the largest is at or below
        the target.
    """
    largest = float(np.max(np.asarray(error)))
    return {
        "max_error_estimate": largest,
        "error_tolerance": _CDF_ERROR_TOLERANCE,
        "error_within_tolerance": largest <= _CDF_ERROR_TOLERANCE,
    }


def _confirm_cdf(model: MetalogCopula, spec: dict, plan: dict) -> dict:
    """The error estimates of the ``cdf`` line's probabilities, from one untimed call.

    The Student-t ``cdf`` returns the probabilities of ``cdf_with_error``, so one call
    of that at the line's points gives the estimates of what was timed. The empirical
    beta CDF is exact and has no estimate, so its record gets no fields.

    Args:
        model: The fitted model.
        spec: The measurement.
        plan: The plan.

    Returns:
        dict: The fields of ``cdf_error_summary`` and ``confirm_s``, the seconds
        the call took; empty for a family without error estimates.
    """
    if not isinstance(model, StudentTMetalogCopula):
        return {}
    began = time.perf_counter()
    _, error = model.cdf_with_error(_query_points(spec, plan))
    summary = cdf_error_summary(error)
    return {**summary, "confirm_s": time.perf_counter() - began}


# How each copula line, but fit, prepares its call from the fitted model, untimed:
# the call, and what preparing it built, to wait for
_COPULA_CALLS = {
    "rvs": _prepare_rvs,
    "logpdf": _prepare_logpdf,
    "cdf": _prepare_cdf,
    "condition": _prepare_condition,
    "conditional_rvs": _prepare_conditional_rvs,
    "conditional_ppf": _prepare_conditional_ppf,
}
# What a copula line adds to its record after it's timed, from the fitted model
_COPULA_CONFIRMATIONS = {"cdf": _confirm_cdf}


def _jitted_fit(data: jax.Array, marginal, variable_ids, family: CopulaFamily):
    """The fit line's call: ``fit_copula`` jitted inside checkify, compiled once."""
    jitted = jax.jit(checkify.checkify(fit_copula), static_argnames=("family",))

    def fit_once():
        err, model = jitted(data, marginal, variable_ids, family=family)
        err.throw()
        return jax.block_until_ready(model)

    return fit_once


def _direct_fit(data: jax.Array, marginal, variable_ids, family: CopulaFamily):
    """The fit_batched line's call: ``fit_copula`` on the (B, n, d) batch, directly.

    A direct call fits the batch as one ``jax.vmap`` of the fit of one dataset, the
    path a batched fit is built for, and its repeated calls compile nothing. Under a
    caller's ``jax.jit`` a batch is fitted one dataset after another (``lax.map``),
    so timing it jitted, as the fit line is timed, would time B of the fit line's
    fits in turn.
    """

    def fit_once():
        model = fit_copula(data, marginal, variable_ids, family=family)
        return jax.block_until_ready(model)

    return fit_once


# How each fit line calls fit_copula on the line's data
_COPULA_FITS = {"fit": _jitted_fit, "fit_batched": _direct_fit}


def _copula_operation(spec: dict, plan: dict, data: jax.Array, variable_ids):
    """The call a copula line times, and the seconds spent preparing it.

    The fit line times ``fit_copula`` jitted inside checkify, so that it compiles once.
    The fit_batched line times ``fit_copula`` called directly on a (B, n, d) batch,
    as ``_direct_fit`` says why. The other lines fit the model eagerly first, untimed.
    The ``condition`` line times ``condition`` jitted inside checkify, as the fit line
    times the fit. The other lines time a public method as a user calls it: the
    model's, or for the conditional lines the scenario's, which is conditioned eagerly
    while preparing. A line with a confirmation in ``_COPULA_CONFIRMATIONS`` also gets
    a call to run after the timing.

    Args:
        spec: The measurement.
        plan: The plan.
        data: The (n, d) sample, or for the fit_batched line the (B, n, d) batch.
        variable_ids: The d variable IDs.

    Returns:
        tuple: A function that runs the operation and blocks until it's done, a
        function that returns the record's fields from the line's confirmation
        (none for most lines), and the seconds spent fitting and conditioning the
        model and drawing the points.
    """
    family = CopulaFamily[spec["method"].upper()]
    marginal = _copula_marginal(spec["K"])
    fit_call = _COPULA_FITS.get(spec["operation"])
    if fit_call:
        return fit_call(data, marginal, variable_ids, family), dict, 0.0
    began = time.perf_counter()
    model = fit_copula(data, marginal, variable_ids, family=family)
    call, prepared = _COPULA_CALLS[spec["operation"]](model, spec, plan)
    jax.block_until_ready((model, prepared))
    prepare_s = time.perf_counter() - began
    confirmation = _COPULA_CONFIRMATIONS.get(spec["operation"])
    confirm = (
        functools.partial(confirmation, model, spec, plan) if confirmation else dict
    )
    return lambda: jax.block_until_ready(call()), confirm, prepare_s


def copula_data(spec: dict, plan: dict) -> jax.Array:
    """The sample a copula line fits: one dataset, or a batch of ``spec["B"]``.

    Args:
        spec: The measurement: its rows ``N``, variables ``D``, batch size ``B``
            and ``correlation``.
        plan: The plan, for its seed.

    Returns:
        jax.Array: For B = 1, the (n, d) sample of the fit stream; otherwise a
        (B, n, d) batch whose dataset b is the sample of stream ``_BATCH_STREAM``
        + b.
    """
    n, d, batch = spec["N"], spec["D"], spec["B"]
    if batch == 1:
        return correlated(plan["seed"], _FIT_STREAM, n, d, spec["correlation"])
    streams = range(_BATCH_STREAM, _BATCH_STREAM + batch)
    return jnp.stack(
        [correlated(plan["seed"], s, n, d, spec["correlation"]) for s in streams]
    )


def measure_copula(spec: dict, plan: dict, clock: CompileClock) -> dict:
    """Time one copula operation on one (n, d) dataset, or a batch of B of them.

    The operations: ``fit``, ``rvs`` of ``points`` draws, ``logpdf`` at ``points``
    values, ``cdf`` at ``points`` values, ``condition`` on the scenario of
    ``copula_condition`` for the model's family, and that scenario's
    ``conditional_rvs`` of ``points`` draws and ``conditional_ppf`` on a (``points``,
    d) array of probabilities, each on one dataset (B = 1); and ``fit_batched``, one
    call that fits a batch of B datasets, reported with no limit. The values are a
    second sample from the data's distribution, so they lie inside every marginal's
    support. The Student-t ``cdf`` line's record also holds the fields of
    ``cdf_error_summary`` and ``confirm_s``, from one ``cdf_with_error`` call at the
    same values after the timing.
    """
    n, d = spec["N"], spec["D"]
    began = time.perf_counter()
    data = jax.block_until_ready(copula_data(spec, plan))
    generate_s = time.perf_counter() - began
    run, confirm, prepare_s = _copula_operation(spec, plan, data, jnp.arange(d))
    _, timing = timed(run, plan["repetitions"], plan["repetition_budget_s"], clock)
    points = spec.get("points")
    record = {
        "mode": spec["operation"],
        "operation": spec["operation"],
        "method": spec["method"],
        "N": n,
        "D": d,
        "K": spec["K"],
        "B": spec["B"],
        "points": points,
        **timing,
        "generate_s": generate_s,
        "prepare_s": prepare_s,
        **confirm(),
    }
    if points:
        record["ns_per_point"] = 1e9 * timing["steady_s"] / points
    return record


MEASUREMENTS = {
    "check": measure_check,
    "correctness": measure_correctness,
    "fit": measure_fit,
    "chunked": measure_chunked,
    "sampling": measure_sampling,
    "copula": measure_copula,
}


def main(argv: list[str]) -> int:
    """Run the measurement in argv[1] and print its record."""
    spec = json.loads(argv[1])
    plan = json.loads(open(spec["plan"]).read())
    clock = CompileClock()
    started, began = utc_now(), time.perf_counter()
    record = MEASUREMENTS[spec["kind"]](spec, plan, clock)
    record = {
        "status": "ok",
        **record,
        "kind": spec["kind"],
        "phase": spec.get("phase"),
        "started": started,
        "ended": utc_now(),
        "wall_s": time.perf_counter() - began,
        "compile_s_total": clock.seconds,
        "host_peak_bytes": host_peak_bytes(),
        **device_memory(),
    }
    print(RESULT_PREFIX + to_json(record), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
