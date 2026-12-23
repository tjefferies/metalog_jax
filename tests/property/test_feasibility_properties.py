"""Property-based tests of the feasibility certificate.

The certificate (``check_feasibility``) decides whether a metalog's quantile
function M never decreases on (0, 1), tails included (Baucells et al. 2025,
Proposition 5 and Algorithm 1). Each property here holds it to a reference
written apart from it:

- P-F1: on coefficient vectors whose scale polynomial is zero at an edge, the
  independent monotonicity check (monotonicity.py) wherever that check decides,
  compared as certificate_agreement.py does for every P-F1 test.
- P-F2 and P-F3: for 3 and for 4 terms, the closed-form feasible sets of
  Baucells et al. (2025), Proposition 6, on both sides of their boundary.
- P-F4: for 5 terms with a2 = a3 = 0, the closed form a4 > |a5| of Baucells et al.
  (2025), Proposition 8.
- P-F5: every model an OLS, Lasso or Feasible fit of heavy-tailed data returns
  passes the certificate and isn't one the monotonicity check decides
  infeasible, and every fit refused as infeasible is one the certificate
  rejects (constitution II).
- P-F6: a three-quantile fit that is accepted passes the certificate and isn't
  one the monotonicity check decides infeasible (Keelin 2016, Propositions 1-4).
- P-F7: a grid search's feasible mark is true exactly when a single fit of the
  same data and settings returns, and false exactly when it is refused as
  infeasible (constitution II).
- P-F8, P-F9 and P-F10: how many modes a metalog's density has, and where, from
  the certificate report's roots (Baucells et al. 2025, Section 4.3 and
  Proposition 1). A 3-term metalog has one mode, near the middle; with both tails
  open, modes outnumber anti-modes by one; and a fixed point separates the two
  modes of a bimodal 5-term metalog.
- P-F11: where the OLS fit is infeasible, a 3-term Feasible fit lies on the
  feasible boundary and no feasible alternative fits better (Baucells et al. 2025,
  Proposition 7).
- P-F13: a metalog built by hand from coefficients is not certified. It
  evaluates as today, with only the grid check, and each certifying step
  (``assert_certified()``, ``fit_copula`` and ``loads(dumps())``) raises the
  infeasibility error exactly when the certificate rejects the coefficients.

P-F12, the limits on the number of terms, is a fixed list of cases in
tests/unit/base/test_parameters.py and tests/unit/copula/test_loaders_term_count.py.

The property names follow contracts/property-catalogue.md, section F, of the
property-contracts spec. A failure shrinks to a minimal counterexample; pin it
with ``@example`` and, if it's a real bug, add a regression test in
tests/feasibility or tests/unit.
"""
# Copyright: Travis Jefferies 2026

import collections
import operator

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, event, example, given
from hypothesis import strategies as st
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import TermOrder
from metalog_jax.grid_search import fit_grid
from metalog_jax.metalog import (
    THETA_3,
    Metalog,
    fit,
    fit_spt_metalog,
)
from metalog_jax.utils import DEFAULT_Y
from tests.property import strategies
from tests.property.certificate_agreement import agreement_failure
from tests.property.copula_helpers import FEW
from tests.property.monotonicity import Verdict, monotonicity_verdict
from tests.property.strategies import (
    A1_RANGE,
    FOUR_TERM_RATIO_RANGE,
    SIGNED_A2,
    SIGNED_BOUNDARY_DISTANCES,
    EdgeZeroBatch,
)

# P-F1 runs 6 to 9 terms at the profile's full count, where 50 examples of 40
# vectors give SC-001's 2,000, and 4, 5 and 16 terms at the reduced count (spec
# SC-001). 20 and 30 terms run only in the local validation run.
FULL_COUNT_TERMS = (6, 7, 8, 9)
REDUCED_COUNT_TERMS = (4, 5, 16)

# P-F1's shrunk counterexample: a six-term vector whose scale polynomial is zero
# at probability 0 to within rounding (a2 is one rounding step above the value
# that makes s(0) exactly 0). On the check's grid M decreases from logit -20 to
# about 0.4, yet the certificate certifies it: its only "root" of M'' is the
# edge itself, probability 0.
# Repeated to fill the 40-row batch, so it reuses the property's compiled shape.
_SHRUNK_EDGE_ZERO_ROW = [
    -0.34375,
    0.05468750000000011,
    0.234375,
    -0.546875,
    0.4375,
    0.25,
]
SHRUNK_EDGE_ZERO_BATCH = EdgeZeroBatch(
    coefficients=np.tile(_SHRUNK_EDGE_ZERO_ROW, (strategies.EDGE_ZERO_BATCH_SIZE, 1)),
    num_terms=len(_SHRUNK_EDGE_ZERO_ROW),
    term_order=TermOrder.KEELIN_2016,
    edge=0,
    exact=False,
)

# The closed forms are compared exactly off a band of this relative width at
# their boundary, where the certificate's rounding may decide either way
# (research.md, R12: exact agreement off this band, with 0 mismatches in the
# review's draws)
CLOSED_FORM_BOUNDARY_BAND = 1e-6


class EdgeZeroCertificatePropertiesTest(parameterized.TestCase):
    """P-F1: at an edge zero the certificate agrees with the monotonicity check."""

    def assert_certificate_agrees(self, batch):
        """Fail with every vector of batch on which the two disagree."""
        failure = agreement_failure(batch)
        if failure is not None:
            self.fail(failure)

    @given(batch=strategies.edge_zero_coefficients(FULL_COUNT_TERMS))
    @example(batch=SHRUNK_EDGE_ZERO_BATCH)
    def test_certificate_agrees_with_the_check_at_6_to_9_terms(self, batch):
        """6 to 9 terms: no false certificate, no false rejection (Prop. 5, Alg. 1)."""
        self.assert_certificate_agrees(batch)

    @FEW
    @given(batch=strategies.edge_zero_coefficients(REDUCED_COUNT_TERMS))
    def test_certificate_agrees_with_the_check_at_4_5_and_16_terms(self, batch):
        """4, 5 and 16 terms: no false certificate, no false rejection (Alg. 1)."""
        self.assert_certificate_agrees(batch)


def _four_term_floor(a2, a3):
    """The 4-term boundary: a4 must exceed this, for a2 > 0 and |a3| < 2 a2.

    M''(y) = 0 at y* = (2 a2 - a3) / (4 a2), and M'(y*) = a4 + 4 a2 - a3 ln((2 a2
    + a3) / (2 a2 - a3)) is the least slope (Baucells et al. 2025, Proposition 6).

    Args:
        a2: The coefficient of logit(y), positive.
        a3: The coefficient of (y - 0.5) logit(y), with |a3| < 2 a2.

    Returns:
        float: The value of a4 at which the least slope is 0.
    """
    return a3 * np.log((2 * a2 + a3) / (2 * a2 - a3)) - 4 * a2


class ClosedFormCertificatePropertiesTest(parameterized.TestCase):
    """P-F2 and P-F3: the certificate against the 3- and 4-term closed forms."""

    def assert_certified_exactly_when(self, a, *, closed_form):
        """The certificate certifies a exactly when the closed form holds."""
        closed_form = bool(closed_form)
        event(f"closed form holds: {closed_form}")
        self.assertEqual(
            strategies.is_certified(a),
            closed_form,
            f"coefficients={a.tolist()}, closed form holds: {closed_form}",
        )

    @given(
        a1=st.floats(*A1_RANGE),
        a2=SIGNED_A2,
        a3_sign=st.sampled_from((-1.0, 1.0)),
        offset=SIGNED_BOUNDARY_DISTANCES,
    )
    def test_three_terms_are_certified_exactly_inside_the_closed_form(
        self, a1, a2, a3_sign, offset
    ):
        """3 terms: certified exactly when |a3| < THETA_3 a2 (Proposition 6)."""
        a3 = a3_sign * (THETA_3 + offset) * abs(a2)
        band = CLOSED_FORM_BOUNDARY_BAND * THETA_3 * abs(a2)
        assume(abs(abs(a3) - THETA_3 * a2) > band)
        self.assert_certified_exactly_when(
            np.array([a1, a2, a3]), closed_form=abs(a3) < THETA_3 * a2
        )

    @given(
        a1=st.floats(*A1_RANGE),
        a2=SIGNED_A2,
        ratio=st.floats(*FOUR_TERM_RATIO_RANGE),
        offset=SIGNED_BOUNDARY_DISTANCES,
    )
    def test_four_terms_are_certified_exactly_inside_the_closed_form(
        self, a1, a2, ratio, offset
    ):
        """4 terms: certified exactly when |a3| < 2 a2 and a4 > the floor (Prop. 6)."""
        a3 = ratio * abs(a2)
        tails_hold = a2 > 0 and abs(a3) < 2 * a2
        assume(abs(abs(a3) - 2 * a2) > CLOSED_FORM_BOUNDARY_BAND * 2 * abs(a2))
        # a4 sits offset * |a2| above or below the floor where the floor is defined
        floor = _four_term_floor(a2, a3) if tails_hold else 0.0
        a4 = floor + offset * abs(a2)
        size = max(abs(a2), abs(a3), abs(a4))  # the coefficients the closed form reads
        assume(not tails_hold or abs(a4 - floor) > CLOSED_FORM_BOUNDARY_BAND * size)
        self.assert_certified_exactly_when(
            np.array([a1, a2, a3, a4]), closed_form=tails_hold and a4 > floor
        )


# P-F5's shrunk counterexample: a 12-term OLS fit, in the Keelin (2016) term
# order, of a Student-t sample (seed 0) returned before every fit was certified,
# though it fails the certificate and decreases on the monotonicity check's grid.
# Repeated to fill the draw, as the shrinker left it.
_SHRUNK_STUDENT_T = ("student_t", 0, 0.0)
SHRUNK_HEAVY_TAILED_DRAW = strategies.HeavyTailedSamples(
    samples=np.tile(
        strategies.heavy_tailed_values(*_SHRUNK_STUDENT_T),
        (strategies.HEAVY_TAILED_DATASETS, 1),
    ),
    families=(_SHRUNK_STUDENT_T[0],) * strategies.HEAVY_TAILED_DATASETS,
    seeds=(_SHRUNK_STUDENT_T[1],) * strategies.HEAVY_TAILED_DATASETS,
    shapes=(_SHRUNK_STUDENT_T[2],) * strategies.HEAVY_TAILED_DATASETS,
    boundedness=MetalogBoundedness.UNBOUNDED,
    lower_bounds=(0.0,) * strategies.HEAVY_TAILED_DATASETS,
    upper_bounds=(0.0,) * strategies.HEAVY_TAILED_DATASETS,
    num_terms=12,
    term_order=TermOrder.KEELIN_2016,
)
# The two fit methods P-F5 counts, as in spec SC-002
_REGRESSION = "OLS or Lasso"
_FEASIBLE = "Feasible"


def _describe_fit(draw, row, params, outcome):
    """Return the failure text for one fit: enough to fix it as a regression case.

    Args:
        draw: The HeavyTailedSamples the dataset comes from.
        row: The dataset's position in the draw.
        params: The fit's MetalogParameters.
        outcome: The fit's FitOutcome.

    Returns:
        str: The dataset's family, seed and shape, the fit settings, the outcome
            and the coefficients at full precision.
    """
    a = None if outcome.a is None else outcome.a.tolist()
    return (
        f"{params.method.name} fit of dataset {row}: family={draw.families[row]!r}, "
        f"seed={draw.seeds[row]}, shape={draw.shapes[row]!r}, "
        f"boundedness={params.boundedness!r}, lower_bound={params.lower_bound!r}, "
        f"upper_bound={params.upper_bound!r}, num_terms={params.num_terms}, "
        f"term_order={params.term_order!r}\n  {outcome.kind}: a={a}"
    )


class FitCertificationPropertiesTest(parameterized.TestCase):
    """P-F5: every fit returned is certified; every refusal is rejected."""

    def assert_fit_is_valid(self, draw, row, params, outcome):
        """Fail unless a returned fit is valid and a refused one is rejected."""
        where = _describe_fit(draw, row, params, outcome)
        if outcome.kind == "returned":
            self.assertTrue(
                strategies.is_certified(outcome.a, params.term_order),
                f"a returned fit fails the certificate:\n{where}",
            )
            self.assertIsNot(
                monotonicity_verdict(outcome.a, order=params.term_order),
                Verdict.INFEASIBLE,
                f"a returned fit decreases on the check's grid:\n{where}",
            )
        elif outcome.kind == "refused":
            self.assertFalse(
                strategies.is_certified(outcome.a, params.term_order),
                f"a fit the certificate accepts was refused ({outcome.message}):"
                f"\n{where}",
            )
        else:
            event(f"{params.method.name} raised another error")

    def test_every_fit_returned_is_certified_and_every_refusal_rejected(self):
        """Heavy tails: fits returned pass the certificate, refusals fail it."""
        tally = collections.Counter()

        @FEW
        @given(draw=strategies.heavy_tailed_samples())
        @example(draw=SHRUNK_HEAVY_TAILED_DRAW)
        def every_fit_is_valid(draw):
            for method in (*strategies.HEAVY_TAILED_METHODS, MetalogFitMethod.Feasible):
                group = (
                    _FEASIBLE if method == MetalogFitMethod.Feasible else _REGRESSION
                )
                for row, (data, params) in enumerate(draw.fit_inputs(method)):
                    outcome = strategies.fit_outcome(data, params)
                    event(f"{method.name} {outcome.kind}")
                    self.assert_fit_is_valid(draw, row, params, outcome)
                    tally[group, outcome.kind] += 1

        every_fit_is_valid()
        # Spec SC-002: at least 80 OLS and Lasso fits under the default profile,
        # each returned or refused as infeasible, and at least one refusal
        fits = tally[_REGRESSION, "returned"] + tally[_REGRESSION, "refused"]
        expected = (
            len(strategies.HEAVY_TAILED_METHODS)
            * strategies.HEAVY_TAILED_DATASETS
            * FEW.max_examples
        )
        self.assertGreaterEqual(fits, expected, f"too few fits: {dict(tally)}")
        self.assertGreater(
            tally[_REGRESSION, "refused"],
            0,
            f"no fit was refused, so the run never reached the failing region: "
            f"{dict(tally)}",
        )


class ThreeQuantileFitPropertiesTest(parameterized.TestCase):
    """P-F6: an accepted three-quantile fit passes the certificate."""

    @given(triplet=strategies.spt_triplets())
    def test_accepted_three_quantile_fit_is_certified(self, triplet):
        """A triplet fit that returns is certified (Keelin 2016, Props. 1-4)."""
        q, params = triplet
        try:
            m = fit_spt_metalog(jnp.asarray(q), params, precomputed_quantiles=True)
        except (AssertionError, checkify.JaxRuntimeError):
            # An infeasible triplet: its closed-form test, or the certificate,
            # refused it
            event("refused")
            return
        event("accepted")
        a = np.asarray(m.a)
        where = f"quantiles={np.asarray(q).tolist()}, params={params!r}, a={a.tolist()}"
        self.assertTrue(
            strategies.is_certified(a, m.term_order),
            f"an accepted fit fails the certificate: {where}",
        )
        self.assertIsNot(
            monotonicity_verdict(a, order=m.term_order),
            Verdict.INFEASIBLE,
            f"an accepted fit decreases on the check's grid: {where}",
        )


def _shared_params(draw, method):
    """Parameters whose bounds contain every dataset of a draw, for one grid.

    A grid shares one set of parameters across its datasets, so the bounds are
    the widest of the draw's: the least lower bound and the greatest upper one.

    Args:
        draw: A HeavyTailedSamples.
        method: The MetalogFitMethod of the grid and the single fits.

    Returns:
        MetalogParameters: The draw's static fields with the shared bounds.
    """
    return MetalogParameters(
        boundedness=draw.boundedness,
        method=method,
        lower_bound=min(draw.lower_bounds),
        upper_bound=max(draw.upper_bounds),
        num_terms=draw.num_terms,
        term_order=draw.term_order,
    )


class GridMarkPropertiesTest(parameterized.TestCase):
    """P-F7: a grid search's feasible mark agrees with the single fit."""

    @FEW
    @given(
        draw=strategies.heavy_tailed_samples(),
        method=st.sampled_from(strategies.HEAVY_TAILED_METHODS),
    )
    @example(draw=SHRUNK_HEAVY_TAILED_DRAW, method=MetalogFitMethod.OLS)
    def test_grid_mark_is_true_exactly_when_the_single_fit_returns(self, draw, method):
        """The mark is true when fit returns and false when it is refused (FR-004)."""
        params = _shared_params(draw, method)
        try:
            result = fit_grid(
                draw.samples, DEFAULT_Y, params, precomputed_quantiles=False
            )
        except checkify.JaxRuntimeError as exc:
            if not strategies.OTHER_FIT_ERRORS.search(str(exc)):
                raise
            event("the grid raised another error")
            return
        marks = np.asarray(result.feasible)
        for row, x in enumerate(draw.samples):
            data = MetalogInputData.from_values(
                jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
            )
            outcome = strategies.fit_outcome(data, params)
            if outcome.kind == "other":
                event(f"{method.name} raised another error")
                continue
            event(f"mark {bool(marks[row])}, fit {outcome.kind}")
            self.assertEqual(
                bool(marks[row]),
                outcome.kind == "returned",
                f"the grid marks the fit {bool(marks[row])}, but the single fit "
                f"{outcome.kind}:\n{_describe_fit(draw, row, params, outcome)}",
            )


# P-F13's fixed rejected case: the coefficients of P-F5's shrunk counterexample,
# a 12-term OLS fit in the Keelin (2016) order that passes the grid check on
# DEFAULT_Y and fails the certificate, recorded before every fit was certified
GRID_PASSING_REJECTED_A = (
    -0.15583227156499346,
    -365.78453033348416,
    171.21934581575547,
    1466.9453029642439,
    -678.8117180572679,
    2347.031374243102,
    -7490.770304904724,
    -874.0955355455928,
    2447.476703106102,
    -3535.1679412264753,
    7025.986585383568,
    818.3970614983152,
)
# Two columns for fit_copula, from a fixed seed: an unbounded marginal's support
# holds any data, and two columns are the fewest fit_copula takes
_COPULA_ROWS = 200
_COPULA_SEED = 20261219


def _quantile_slopes(a, order, y):
    """M'(y) of the unbounded metalog, built in NumPy from the papers' basis.

    Term j is (y - 1/2)^p logit(y)^l (Keelin 2016, Definition 1; Baucells et al.
    2025, Section 2), whose derivative is p (y - 1/2)^(p - 1) logit(y)^l, plus
    (y - 1/2)^p / (y (1 - y)) when l = 1.

    Args:
        a: Coefficients, shape (num_terms,).
        order: The TermOrder they are written in.
        y: Probabilities in (0, 1).

    Returns:
        np.ndarray: M'(y) at each probability.
    """
    y = np.asarray(y, dtype=np.float64)
    x, logit = y - 0.5, np.log(y / (1 - y))
    slopes = np.zeros_like(y)
    for j, coefficient in enumerate(a, start=1):
        power, with_logit = strategies.term_power(j, order)
        term = power * x ** max(power - 1, 0) * (logit if with_logit else 1.0)
        if with_logit:
            term = term + x**power / (y * (1 - y))
        slopes += coefficient * term
    return slopes


class HandBuiltMetalogPropertiesTest(parameterized.TestCase):
    """P-F13: a hand-built metalog is certified only at a certifying step."""

    def assert_refused_exactly_when_rejected(self, step, *, certified, where):
        """Run step; it must raise the infeasibility error exactly when rejected."""
        if certified:
            step()
            return
        with self.assertRaisesRegex(
            checkify.JaxRuntimeError, strategies.INFEASIBILITY_MESSAGE, msg=where
        ):
            step()

    @FEW
    @given(
        a=strategies.coefficient_vectors(),
        order=st.sampled_from(strategies.TERM_ORDERS),
    )
    @example(a=np.array(GRID_PASSING_REJECTED_A), order=TermOrder.KEELIN_2016)
    def test_certifying_steps_raise_exactly_for_rejected_coefficients(self, a, order):
        """Evaluation keeps the grid check; certifying steps run the certificate."""
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=len(a),
            term_order=order,
        )
        m = Metalog(params, jnp.asarray(a, dtype=jnp.float64))
        slopes = _quantile_slopes(a, order, DEFAULT_Y)
        # Rounding can decide a slope within float64 error of 0 either way
        assume(np.min(np.abs(slopes)) > 1e-9 * np.max(np.abs(a)))
        grid_passes = bool(np.all(slopes > 0))
        certified = strategies.is_certified(a, order)
        verdict = monotonicity_verdict(a, order=order)
        event(f"grid check passes: {grid_passes}, certified: {certified}")
        where = f"a={np.asarray(a).tolist()}, term_order={order!r}"
        self.assertFalse(
            certified and verdict is Verdict.INFEASIBLE,
            f"the certificate accepts a decreasing metalog: {where}",
        )
        # Evaluation runs the grid check alone, as before (FR-002a)
        if grid_passes:
            self.assertTrue(np.all(np.isfinite(m.ppf(DEFAULT_Y))), where)
        else:
            with self.assertRaises(checkify.JaxRuntimeError, msg=where):
                m.ppf(DEFAULT_Y)
        data = np.random.default_rng(_COPULA_SEED).normal(size=(_COPULA_ROWS, 2))
        for step in (
            m.assert_certified,
            lambda: fit_copula(jnp.asarray(data), [m, m], [0, 1]),
            lambda: Metalog.loads(m.dumps()),
        ):
            self.assert_refused_exactly_when_rejected(
                step, certified=certified, where=where
            )


# P-F8: a 3-term mode is at y = 1/2 - a3 / (4 a2), and |a3| < THETA_3 a2 bounds it
# to [1/2 - THETA_3 / 4, 1/2 + THETA_3 / 4], about [0.0832, 0.9168] (Baucells et
# al. 2025, Section 4.3)
THREE_TERM_MODE_RANGE = (0.5 - THETA_3 / 4, 0.5 + THETA_3 / 4)
# P-F10: the inflection points of (y (1 - y))^2, about 0.2113 and 0.7887. The
# upper one lies between the two modes of a bimodal 5-term metalog when a5 > 0,
# and the lower one when a5 < 0 (Baucells et al. 2025, Section 4.3, as the spec's
# FR-034 corrects it)
BIMODAL_SEPARATING_POINTS = ((3 - np.sqrt(3)) / 6, (3 + np.sqrt(3)) / 6)
# The counterexample to P-F10's first statement, "exactly one mode has probability
# in (0.2113, 0.7887)": a feasible metalog with a5 > 0 whose modes are at 0.1734
# and 0.9931, neither in the interval. Its mirror image has a5 < 0 and modes at
# 0.0069 and 0.8266.
NO_MODE_IN_THE_MIDDLE = (0.0, 1.0, -1.98, 12.0, 40.0)
# P-F10 reads only the coefficients of a drawn metalog
BIMODAL_FIVE_TERM_COEFFICIENTS = strategies.bimodal_five_term_metalogs().map(
    operator.attrgetter("a")
)
# P-F9: a tail is open when s at its end is positive beyond the 1e-12 band of an
# edge zero, relative to the coefficients' size (spec Terms, "Edge zero")
EDGE_ZERO_BAND = 1e-12


def _report_modes_and_anti_modes(a):
    """The certificate report's modes and anti-modes, as probabilities.

    Args:
        a: Coefficients.

    Returns:
        tuple: The roots of M'' that are modes, and those that are anti-modes.
    """
    report = strategies.feasibility_report(a)
    roots = np.asarray(report.roots)
    is_mode = np.asarray(report.is_mode)
    found = ~np.isnan(roots)
    return roots[found & is_mode], roots[found & ~is_mode]


class FiveTermClosedFormCertificatePropertiesTest(parameterized.TestCase):
    """P-F4: the certificate against the 5-term closed form with a2 = a3 = 0."""

    @given(
        a1=st.floats(*A1_RANGE),
        a5=SIGNED_A2,  # a2's sizes and signs: this closed form is scale-free too
        offset=SIGNED_BOUNDARY_DISTANCES,
    )
    def test_five_terms_without_logit_terms_are_certified_exactly_when_a4_wins(
        self, a1, a5, offset
    ):
        """a2 = a3 = 0: certified exactly when a4 > |a5| (Proposition 8).

        With no logit terms M'(y) = a4 + 2 a5 (y - 1/2), whose least value on
        [0, 1] is a4 - |a5|.
        """
        a4 = (1 + offset) * abs(a5)
        assume(abs(a4 - abs(a5)) > CLOSED_FORM_BOUNDARY_BAND * abs(a5))
        closed_form = a4 > abs(a5)
        event(f"closed form holds: {closed_form}")
        a = np.array([a1, 0.0, 0.0, a4, a5])
        self.assertEqual(
            strategies.is_certified(a),
            closed_form,
            f"coefficients={a.tolist()}, closed form holds: {closed_form}",
        )


class ModePropertiesTest(parameterized.TestCase):
    """P-F8, P-F9 and P-F10: how many modes there are, and where (Section 4.3)."""

    @given(a=strategies.three_term_coefficients())
    def test_three_terms_have_one_mode_within_the_bounds(self, a):
        """3 terms: exactly one mode, at probability in [0.0832, 0.9168]."""
        modes, anti_modes = _report_modes_and_anti_modes(a)
        self.assertLen(modes, 1, f"coefficients={a}, modes={modes}")
        self.assertEmpty(anti_modes, f"coefficients={a}")
        low, high = THREE_TERM_MODE_RANGE
        self.assertBetween(float(modes[0]), low, high, f"coefficients={a}")

    @given(m=st.one_of(strategies.metalogs(), strategies.bimodal_five_term_metalogs()))
    def test_with_both_tails_open_modes_outnumber_anti_modes_by_one(self, m):
        """Both tails open: modes = anti-modes + 1 (Proposition 1)."""
        a = np.asarray(m.a)
        band = EDGE_ZERO_BAND * float(np.max(np.abs(a)))
        assume(min(strategies.s_at_ends(a, m.term_order)) > band)
        modes, anti_modes = _report_modes_and_anti_modes(a)
        event(f"{m.num_terms} terms, {modes.size} modes")
        self.assertLen(
            modes,
            anti_modes.size + 1,
            f"coefficients={a.tolist()}, modes={modes}, anti-modes={anti_modes}",
        )

    @FEW
    @given(a=BIMODAL_FIVE_TERM_COEFFICIENTS)
    @example(a=NO_MODE_IN_THE_MIDDLE)
    @example(a=strategies.mirror_coefficients(NO_MODE_IN_THE_MIDDLE))
    def test_a_fixed_point_separates_the_modes_of_a_bimodal_five_term_metalog(self, a):
        """Bimodal 5 terms: 0.7887 is between the modes if a5 > 0, else 0.2113.

        So at most one mode has probability in (0.2113, 0.7887) (Section 4.3, as
        FR-034 corrects it). With a5 > 0, q(y) = y^2 (1 - y)^2 M''(y) = 2 a5 (y (1
        - y))^2 + a2 (2 y - 1) + a3 / 2 rises through 0 at each mode and falls
        through 0 at the anti-mode between them. q' = 4 a5 y (1 - y) (1 - 2 y) + 2
        a2 is negative only above 1/2, where it falls up to 0.7887 and rises after.
        So q turns down at or below 0.7887 and up again at or above it, with the
        first mode before the one turn and the second after the other. Mirroring
        gives the case a5 < 0.
        """
        a = np.asarray(a)
        modes, _ = _report_modes_and_anti_modes(a)
        message = f"coefficients={a.tolist()}, modes={modes.tolist()}"
        self.assertLen(modes, 2, message)
        low, high = BIMODAL_SEPARATING_POINTS
        event(f"a5 > 0: {a[4] > 0}")
        separating_point = high if a[4] > 0 else low
        self.assertLess(modes.min(), separating_point, message)
        self.assertGreater(modes.max(), separating_point, message)


# P-F11: the Feasible solver keeps y (1 - y) M'(y) at least 1e-6 of the data's
# spread above 0, so its fit sits that far inside the boundary. The spec allows a
# relative 1e-3 for it (research.md, R12; the review measured 8e-6). Over 500
# draws the fit was within 3.5e-5 of the boundary and of the ray's least squares.
BEST_FEASIBLE_FIT_TOLERANCE = 1e-3
# The direction in which a1 alone changes: a shift, which feasibility ignores
SHIFT = (1.0, 0.0, 0.0)


def _boundary_ray(side):
    """The direction of the boundary ray a3 = side THETA_3 a2 (Proposition 6).

    Args:
        side: 1.0 or -1.0, the sign of a3 on the ray.

    Returns:
        tuple: A coefficient vector on the ray, with a1 = 0.
    """
    return (0.0, 1.0, side * THETA_3)


def _boundary_ray_least_squares(basis, x, side):
    """The least-squares fit among a = (a1, t, side THETA_3 t), with a1 and t free.

    Proposition 7's explicit best feasible fit, as a least-squares problem in two
    unknowns.

    Args:
        basis: The 3-term basis at the data's probabilities.
        x: The data's quantiles.
        side: 1.0 or -1.0, the sign of a3 on the ray.

    Returns:
        The 3 coefficients.
    """
    directions = np.array([SHIFT, _boundary_ray(side)])
    (a1, t), *_ = np.linalg.lstsq(basis @ directions.T, x, rcond=None)
    return a1 * directions[0] + t * directions[1]


def _relative_gains(basis, x, a, directions):
    """How fast the sum of squared errors falls from a along each direction.

    The fall per unit step along d is 2 r . (Y d), for the residual r = x - Y a.
    It is given as the cosine of the angle between r and Y d, its share of the
    largest fall a direction could give.

    Args:
        basis: The basis Y at the data's probabilities.
        x: The data's quantiles.
        a: The coefficients to step from.
        directions: Coefficient vectors, one per row.

    Returns:
        A cosine per direction: positive where a small step lowers the error.
    """
    residual = x - basis @ a
    steps = basis @ np.asarray(directions).T
    sizes = np.linalg.norm(residual) * np.linalg.norm(steps, axis=0)
    return residual @ steps / sizes


class BestFeasibleFitPropertiesTest(parameterized.TestCase):
    """P-F11: the 3-term Feasible fit where the OLS fit is infeasible (Prop. 7)."""

    @FEW
    @given(inputs=strategies.skewed_three_term_fit_inputs())
    def test_three_term_feasible_fit_is_optimal_on_the_boundary(self, inputs):
        """OLS infeasible: the fit is on |a3| = THETA_3 a2 and no feasible fit beats it.

        It is the least-squares fit on the boundary ray on the OLS fit's side.
        Every feasible alternative is a shift of a1 plus a nonnegative combination
        of the two rays. So the error falls towards none of them, to first order,
        when it falls neither along the shift nor along the fit's own ray, in
        either direction, nor along the other ray.
        """
        data, params = inputs
        x = np.asarray(data.x)
        basis = strategies.basis(np.asarray(data.y), params.num_terms)
        ols, *_ = np.linalg.lstsq(basis, x, rcond=None)
        # The OLS fit is infeasible (P-F2's closed form). With a2 > 0, as increasing
        # quantiles give, the nearest ray is the one on the side of a3's sign.
        assume(0 < THETA_3 * ols[1] < abs(ols[2]))
        side = float(np.sign(ols[2]))
        event(f"a3 = {side:+.0f} THETA_3 a2")
        a = np.asarray(fit(data, params).a)
        message = f"fit={a.tolist()}, OLS={ols.tolist()}"
        expected = _boundary_ray_least_squares(basis, x, side)
        # The tolerance is relative to the larger of a2 and a3; a1 is a shift
        margin = BEST_FEASIBLE_FIT_TOLERANCE * THETA_3 * expected[1]
        self.assertAlmostEqual(side * a[2], THETA_3 * a[1], delta=margin, msg=message)
        np.testing.assert_allclose(a, expected, rtol=0, atol=margin, err_msg=message)
        along_shift, along_ray, to_other_ray = _relative_gains(
            basis, x, a, [SHIFT, _boundary_ray(side), _boundary_ray(-side)]
        )
        # A cosine is already relative, so the same tolerance bounds each gain
        self.assertAlmostEqual(
            along_shift, 0, delta=BEST_FEASIBLE_FIT_TOLERANCE, msg=message
        )
        self.assertAlmostEqual(
            along_ray, 0, delta=BEST_FEASIBLE_FIT_TOLERANCE, msg=message
        )
        self.assertLessEqual(to_other_ray, BEST_FEASIBLE_FIT_TOLERANCE, message)


if __name__ == "__main__":
    absltest.main()
