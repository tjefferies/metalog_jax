"""Property-based tests of robustness: special floats, inputs, saves, determinism.

Each property covers a metalog, and a joint model and a scenario of both copula
families (FR-047a). P-X1 also covers dimensions 2 and 4, both term orders and
the suite's three dependence cases, and its dimension-4 models have a marginal
of each boundedness type. P-X5 draws metalogs of every boundedness type and
both term orders, and those dimension-4 models. P-X2 covers a joint model and a
scenario, over the same dimensions and types. The others hold one dimension
and term order, which FR-047a does not ask them to vary:

- P-X1: evaluating a joint model's or a scenario's log density, density and
  cumulative probability, and a metalog's cumulative probability, survival
  function and density at a value, never raises for any float query:
  not-a-number, the infinities, the largest finite number and the subnormal
  numbers included. Every cumulative probability that reads no not-a-number
  coordinate lies in [0, 1] (FR-040). What a not-a-number coordinate gives is
  P-X2's to state. A metalog's pdf and logpdf take a probability in (0, 1) and
  raise outside it, and FR-040 states no rule for a probability query, so they
  aren't P-X1's.
- P-X2: a joint model's or a scenario's log density, density or cumulative
  probability is NaN exactly when a coordinate it reads is NaN, and every
  other cumulative probability lies in [0, 1] (FR-040). A joint result reads
  every coordinate; a scenario's log density and density read every column but
  the exact-value ones; and its per-variable cumulative probability reads its
  own column only.
- P-X4: fitting, conditioning, evaluating and sampling leave their read-only
  array arguments and their list arguments unchanged, and leave the model's and
  the scenario's saved form unchanged (FR-042).
- P-X5: saving, loading and saving again give the same text and identical
  outputs, for metalogs of every boundedness type and both term orders,
  three-quantile metalogs, joint models and scenarios, and the same after a
  flatten and unflatten of the pytree (FR-043).
- P-X6: a fit, a conditioning or an evaluation made twice gives identical
  results, a point alone gives the same bits as that point in a batch, and the
  feasibility certificate and the highest mode give a coefficient vector alone
  what they give each row of a batch under jax.vmap. A Feasible fit of a dataset
  alone and in a batch is the one exception: it agrees within FR-045's
  tolerances, with the same verdict and number of exchange iterations (FR-045).
- P-X7: four threads evaluating and sampling one model at once give the
  results one thread gives, bit for bit (FR-045).
- P-X8: two new processes with different hash seeds give identical results
  (FR-045).
- P-X9: saving and loading change the named file and nothing else: no other
  file in its folder, no temporary file, no open file or thread left behind,
  and the working directory, environment, warning filters and shared random
  states as they were (FR-046).

"Identical" is bit for bit, on one backend, platform and set of library
versions. The joint models of P-X1, P-X5 and P-X7 to P-X9 are fitted once per
family, dimension, term order and dependence case, from fixed data, and the
examples draw only the queries and conditions, so each evaluator compiles once
per family, dimension and term order (research.md, R11). P-X1's joint-model and
scenario property, whose Student-t cumulative probability at dimension 4 takes
seconds a call, runs at the suite's reduced example count (FR-050). The
property names follow contracts/property-catalogue.md, section X, of the
property-contracts spec. A failure shrinks to a minimal counterexample; pin it
with ``@example`` and, if it's a real bug, add a regression test in tests/unit
or tests/integration.
"""
# Copyright: Travis Jefferies 2026

import functools
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, NamedTuple
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import example, given
from hypothesis import strategies as st

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula.base import ConditionalMetalogCopula, MetalogCopula
from metalog_jax.copula.enums import ConditionMode, CopulaFamily
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import (
    TermOrder,
    best_feasible_fit,
    check_feasibility,
    get_engine,
    highest_mode,
)
from metalog_jax.grid_search import fit_grid
from metalog_jax.metalog import Metalog, SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.feasibility.test_batch_invariance import REPRO, REPRO_ENGINE
from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_METHODS,
    _FIXED_NUM_ROWS,
    FEW,
    _condition,
    _condition_arrays,
    _fit_dataset,
    _interior_uniforms,
    _to_variable_scale,
)

# Seven terms, so the two term orders give different functions; one count
# bounds compilation, as in copula_helpers.py
NUM_TERMS: Final = 7
# The seed of the fixed joint-model data, and its one row count
FIXED_DATA_SEED: Final = 20261220
FIXED_NUM_ROWS: Final = min(strategies.COPULA_SAMPLE_SIZES)
# The dimension, term order and dependence of the properties FR-047a asks to
# cover a metalog and both families only, so that they share compiled functions
ROBUSTNESS_DIM: Final = min(strategies.COPULA_DIMS)
ROBUSTNESS_ORDER: Final = TermOrder.METALOG_2
ROBUSTNESS_DEPENDENCE: Final = strategies.DEPENDENCE[1]
# The dimension whose fixed models have a marginal of each boundedness type
ALL_TYPES_DIM: Final = len(strategies.BOUNDEDNESS)
# Query points per example: one array shape, so each evaluator compiles once
NUM_QUERIES: Final = 8
# Copula-scale levels of the metalog's in-support queries and quantile probabilities
QUERY_LEVELS: Final = np.linspace(0.05, 0.95, NUM_QUERIES)
# The shape of the fixed metalog's gamma data
GAMMA_SHAPE: Final = 3.0
# Draws per sample, and the seed they are drawn with
NUM_DRAWS: Final = 64
DRAW_SEED: Final = 3
# The floats FR-040 names: not-a-number, both infinities, the largest finite
# number, the smallest subnormal and the smallest normal number, each with both
# signs, and both zeros
SPECIAL_FLOATS: Final = (
    math.nan,
    math.inf,
    -math.inf,
    sys.float_info.max,
    -sys.float_info.max,
    math.ulp(0.0),
    -math.ulp(0.0),
    sys.float_info.min,
    -sys.float_info.min,
    0.0,
    -0.0,
)
# One query coordinate: None keeps the in-support point (which shrinking
# prefers), else a special float or any float at all
QUERY_COORDINATES: Final = st.one_of(
    st.none(), st.sampled_from(SPECIAL_FLOATS), st.floats()
)
# The batch size P-X6 certifies a vector in. In a batch of seven jax.vmap turns
# the certificate's products into matrix products that add in another order, and
# the pinned vector's report differed there as it did in a batch of one; one
# size keeps the compilations to two per function, term count and order (FR-050)
CERTIFICATE_BATCH_SIZE: Final = 7
# FR-045's tolerances for a Feasible fit of one dataset alone and in a batch, where
# the exchange method's projection turns rounding in the least-squares start into
# differences of up to about 5e-7 of the largest coefficient (correction of
# 2026-12-21): the coefficients' largest difference, as a fraction of the largest
# coefficient alone, and each residual sum's difference relative to it alone
FEASIBLE_COEFFICIENT_TOLERANCE: Final = 1e-6
FEASIBLE_RESIDUAL_TOLERANCE: Final = 1e-6
# The term count of P-X6's Feasible fits: the pinned datasets', and one count
# bounds compilation
FEASIBLE_NUM_TERMS: Final = 5
# The batch size P-X6 fits a dataset in, with fit_grid and under jax.vmap: the
# certificate's, so the vmap of best_feasible_fit compiles one shape
FEASIBLE_BATCH_SIZE: Final = CERTIFICATE_BATCH_SIZE
# Two Student-t datasets, as quantiles at DEFAULT_Y in hexadecimal, of the probe
# that found Feasible fits differ alone and in a batch: the second and third it
# drew from np.random.default_rng(7) (degrees of freedom uniform in [1.5, 10],
# scale in [0.1, 100], shift in [-50, 50]). With 5 terms and TermOrder.KEELIN_2016
# the first's least-squares fit is feasible, and alone and in a batch of one it
# differed by 3 units in the last place; the second takes 4 exchange iterations,
# and fit alone and fit_grid differed by about 1e-8 of its largest coefficient
PROBE_QUANTILES: Final = (
    "-0x1.47093457fb384p+7 -0x1.414498451726fp+7 -0x1.389dae28c10cfp+7 "
    "-0x1.2de0a219aad1dp+7 -0x1.2634b5c1a4f10p+7 -0x1.23162761eb365p+7 "
    "-0x1.19b8e92af0253p+7 -0x1.051077f41d6f8p+7 -0x1.d25edc7d1288dp+6 "
    "-0x1.c93e805a1b343p+6 -0x1.b209263afbac5p+6 -0x1.aebd99578d427p+6 "
    "-0x1.982d1702c89c4p+6 -0x1.70a21629f6039p+6 -0x1.596285fdd153dp+6 "
    "-0x1.4b4511394c0e5p+6 -0x1.465df4cbe46c1p+6 -0x1.3b81929c9a380p+6 "
    "-0x1.32df61b851e5bp+6 -0x1.294855d6e3fefp+6 -0x1.21b6c82133cbcp+6 "
    "-0x1.1fe1cf3b65f39p+6 -0x1.0809472e3c32ep+6 -0x1.feb7bb60c0d5bp+5 "
    "-0x1.df20f2a6c8a24p+5 -0x1.c889c7b32bc04p+5 -0x1.c35772f1d6eb6p+5 "
    "-0x1.a050783679c7cp+5 -0x1.939f9b10df2e0p+5 -0x1.9166d1cb65880p+5 "
    "-0x1.7c6a41b7f650ap+5 -0x1.719aa350b4454p+5 -0x1.68f8b1550ae84p+5 "
    "-0x1.472a4cf3c848cp+5 -0x1.3e7a3a13de6d6p+5 -0x1.383ab50fc65adp+5 "
    "-0x1.2585fe3844cddp+5 -0x1.0b01bc724706fp+5 -0x1.fdf61e31d9d8cp+4 "
    "-0x1.d7fe6caf5bb31p+4 -0x1.af738bc1a1695p+4 -0x1.8db46f501ebb4p+4 "
    "-0x1.7c6875736979dp+4 -0x1.714e83d168a16p+4 -0x1.629730d3a9107p+4 "
    "-0x1.4cba48b613fb0p+4 -0x1.38102cda2ccc1p+4 -0x1.334b5de658356p+4 "
    "-0x1.1137ecfd2918fp+4 -0x1.ff2ccd255d03bp+3 -0x1.fa5ae52c1881cp+3 "
    "-0x1.d7ac7055e09bap+3 -0x1.b42116bbc7f0ap+3 -0x1.ad55416940fd7p+3 "
    "-0x1.a8a3bedfa43c4p+3 -0x1.825a6b9624514p+3 -0x1.5d98a0706a439p+3 "
    "-0x1.f704c91d19bf8p+2 -0x1.8488c28e5a6d8p+2 -0x1.2b90bc041c7a8p+2 "
    "-0x1.6cdba74bb6f83p+1 0x1.d49c9dd277adcp-1 0x1.bf56421e7f750p+1 "
    "0x1.5dd6a53fb2e8cp+2 0x1.97ec9630fd94fp+2 0x1.d9b8d7b08e639p+2 "
    "0x1.1cf658d264916p+3 0x1.a644ce3dc625ep+3 0x1.0f3eea66c7a05p+4 "
    "0x1.2326ee6a92c13p+4 0x1.2c0b7f910fde5p+4 0x1.3b5c766a85eddp+4 "
    "0x1.4374e5c13808bp+4 0x1.55afed0218cc9p+4 0x1.67d3c28b1d5a4p+4 "
    "0x1.6e0d506d684cbp+4 0x1.dac5b1cd9a89fp+4 0x1.e8b75f4b0082bp+4 "
    "0x1.f1e252d281c53p+4 0x1.f8bb8a4862d9dp+4 0x1.0cd5eca22721fp+5 "
    "0x1.321626de9091ap+5 0x1.3c000ad01c592p+5 0x1.3df80eefc4058p+5 "
    "0x1.432311ccd7a69p+5 0x1.4a6c37014aaabp+5 0x1.56e1c4ce80b82p+5 "
    "0x1.73b19d0ea89acp+5 0x1.a4944506191a8p+5 0x1.d6124924eb100p+5 "
    "0x1.dc89da6a2b122p+5 0x1.e13aabf51850fp+5 0x1.fadf6e0575662p+5 "
    "0x1.1b2e9e932fe4ep+6 0x1.2b75f5ad9f95ap+6 0x1.32f6512669ca2p+6 "
    "0x1.4bce4d618e1dcp+6 0x1.5813057fd7833p+6 0x1.5b1d5d976501cp+6 "
    "0x1.021ac1e77858fp+7 0x1.1f5edb846ea14p+7 0x1.530c2ffe80a1bp+7 "
    "0x1.5cca83afc2314p+7 0x1.63248bff99f2fp+7 0x1.6760918a29c97p+7"
)
EXCHANGE_QUANTILES: Final = (
    "-0x1.811f590938eb6p+0 -0x1.43e19b0175281p+0 -0x1.d009fbeb9f065p-1 "
    "0x1.d3ff57c63af60p-6 0x1.857c562a37aaap+3 0x1.ad35ec2f7872ap+3 "
    "0x1.f9f76c51de23dp+3 0x1.22580af72a3acp+4 0x1.368e097a1def1p+4 "
    "0x1.3c473443b11adp+4 0x1.421ced3a3a399p+4 0x1.445eefa178278p+4 "
    "0x1.4997b13bf5e05p+4 0x1.4cf38f3fd1df4p+4 0x1.4f743d71b0eaap+4 "
    "0x1.5198c68466ba5p+4 0x1.5256a447d9eb4p+4 0x1.60c396b29971cp+4 "
    "0x1.6d163274d3bb0p+4 0x1.71f6435f91c9dp+4 0x1.7432de37f5280p+4 "
    "0x1.799716149a6f5p+4 0x1.8099ad6ad4cadp+4 0x1.866bd969980b7p+4 "
    "0x1.8964cc6d86b53p+4 0x1.92a769dd29e5ep+4 0x1.93d2f46d4b5b7p+4 "
    "0x1.95282fc358ac4p+4 0x1.9e8b6feae96fcp+4 0x1.a4418d2245cecp+4 "
    "0x1.a75091f3ba486p+4 0x1.ab189185d2d49p+4 0x1.b60b7a94f44d2p+4 "
    "0x1.b951782e30a6ep+4 0x1.b9fecf6ab7756p+4 0x1.bc41438256e11p+4 "
    "0x1.be7cacf152d03p+4 0x1.c010143b78332p+4 0x1.c42a32b630eb8p+4 "
    "0x1.c6f2d97a6200cp+4 0x1.c7aa5e7189273p+4 0x1.c84514eecbd16p+4 "
    "0x1.cc51d447aee24p+4 0x1.cef11cd25f080p+4 0x1.d3af7af05f401p+4 "
    "0x1.d5f8a502d2299p+4 0x1.d6d5fa0299de8p+4 0x1.d92edb4d75904p+4 "
    "0x1.dd3d8d16c04abp+4 0x1.e1331f45b8466p+4 0x1.e553a66bca803p+4 "
    "0x1.e896a7e2c3ed7p+4 0x1.e9e6cc1089d6fp+4 0x1.f36940aad3168p+4 "
    "0x1.f56b85e6176d1p+4 0x1.f6d57221855f6p+4 0x1.f7126fec5302bp+4 "
    "0x1.f84f59a9f6e94p+4 0x1.fc0513514c790p+4 0x1.fe18dfeee1e92p+4 "
    "0x1.00bfbc5a620f2p+5 0x1.016fb602b2ff2p+5 0x1.0283102b403f4p+5 "
    "0x1.039230034dce7p+5 0x1.040f81068be39p+5 0x1.05d456f078badp+5 "
    "0x1.077edeef68755p+5 0x1.089a1f0f51875p+5 0x1.09800e5de3c0cp+5 "
    "0x1.09e465ca35744p+5 0x1.0b69e772c022ap+5 0x1.0cb0db7d94768p+5 "
    "0x1.0e8b33473e827p+5 0x1.105ce01d1d0f8p+5 0x1.10bc9ef45afc8p+5 "
    "0x1.11caae086e4bep+5 0x1.14231fa2b8219p+5 0x1.148dc0127f837p+5 "
    "0x1.1592946afc7d9p+5 0x1.15e126e8c8b10p+5 0x1.163d6767cb0a7p+5 "
    "0x1.18562ffe4ffecp+5 0x1.1e4b5f822d47dp+5 0x1.1ff582b3e0073p+5 "
    "0x1.22006dc87f097p+5 0x1.24d43a57b2d6bp+5 0x1.2b5bcc6d1a9f1p+5 "
    "0x1.2e1dd2dacc0e9p+5 0x1.31794d78a6a33p+5 0x1.3634d61d577b8p+5 "
    "0x1.3979d23f76568p+5 0x1.4064060bb4263p+5 0x1.4745e07ad95d6p+5 "
    "0x1.4cfda3f2d647ap+5 0x1.65780f2d5c8e6p+5 0x1.762777c1e14cfp+5 "
    "0x1.7d80ba30d805ap+5 0x1.9046c14a7bf7dp+5 0x1.9631a2fae7582p+5 "
    "0x1.be7f5a4011d95p+5 0x1.03227edcf5130p+6 0x1.56ed9272914bfp+6 "
    "0x1.1d20cdbc861a8p+7 0x1.7a0be5e179e55p+7 0x1.b7fdf5fa1c6c8p+7"
)
# Threads of P-X7, and the hash seeds of P-X8's two processes
NUM_THREADS: Final = 4
HASH_SEEDS: Final = ("1", "2718")
# How long one new process of P-X8 may take: it imports JAX and compiles its
# subjects' functions, under a minute on a loaded laptop
PROCESS_TIMEOUT_SECONDS: Final = 600
REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[2]
# Where the process's open file descriptors are listed, on macOS and Linux
OPEN_DESCRIPTORS: Final = "/dev/fd"
# The environment variables that name the temporary folder (tempfile.gettempdir)
TEMPORARY_VARIABLES: Final = ("TMPDIR", "TEMP", "TMP")
# File names P-X9 saves to: plain, with a space, non-ASCII, and with no suffix
SAVED_FILE_NAMES: Final = ("model.json", "saved model.json", "modèle.json", "model")
# What each new process of P-X8 runs: print the fixed subjects' digests as JSON
DIGEST_SCRIPT: Final = (
    "import json\n"
    "from tests.property.test_robustness_properties import (\n"
    "    PROCESS_SUBJECTS, fixed_digests\n"
    ")\n"
    "print(json.dumps(fixed_digests(PROCESS_SUBJECTS)))\n"
)


def quantiles_from_hex(text) -> np.ndarray:
    """The floats a whitespace-separated text of hexadecimal floats spells.

    Args:
        text: The text, as float.hex writes each float.

    Returns:
        np.ndarray: The float64 values, in order.
    """
    return np.array([float.fromhex(value) for value in text.split()])


def feasible_quantiles():
    """Quantiles at DEFAULT_Y of a drawn sample, for a Feasible fit.

    Returns:
        A strategy of float64 arrays shaped like DEFAULT_Y.
    """
    return strategies.samples().map(lambda x: np.quantile(x, np.asarray(DEFAULT_Y)))


def feasible_params(term_order):
    """Unbounded Feasible fit settings with FEASIBLE_NUM_TERMS terms.

    Args:
        term_order: The TermOrder.

    Returns:
        MetalogParameters: The settings.
    """
    return MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=FEASIBLE_NUM_TERMS,
        term_order=term_order,
    )


def read_only(values, dtype=np.float64) -> np.ndarray:
    """A copy of values that can't be written to.

    Args:
        values: An array or a nested sequence of numbers.
        dtype: The copy's dtype.

    Returns:
        np.ndarray: The copy, with its write flag off.
    """
    array = np.array(values, dtype=dtype)
    array.flags.writeable = False
    return array


def digest(arrays) -> str:
    """The SHA-256 digest of arrays' dtypes, shapes and bytes, in order.

    Args:
        arrays: Arrays or array-likes.

    Returns:
        str: The hexadecimal digest.
    """
    sha = hashlib.sha256()
    for value in arrays:
        array = np.asarray(value)
        sha.update(f"{array.dtype.str}{array.shape}".encode())
        sha.update(array.tobytes())
    return sha.hexdigest()


def draw_params(seed=DRAW_SEED):
    """jax.random sampling parameters for NUM_DRAWS draws.

    Args:
        seed: The sampling seed.

    Returns:
        MetalogRandomVariableParameters: The sampling parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=seed), size=NUM_DRAWS
    )


def fixed_entries(boundedness, term_order):
    """Feasible fit settings for each column of a fixed-mix dataset.

    Args:
        boundedness: Each column's MetalogBoundedness.
        term_order: The TermOrder of every marginal.

    Returns:
        list[MetalogParameters]: One entry per column, on the column's fixed
            support (strategies.SUPPORT_BOUNDS).
    """
    return [
        MetalogParameters(
            boundedness=b,
            method=MetalogFitMethod.Feasible,
            lower_bound=strategies.SUPPORT_BOUNDS[b][0],
            upper_bound=strategies.SUPPORT_BOUNDS[b][1],
            num_terms=NUM_TERMS,
            term_order=term_order,
        )
        for b in boundedness
    ]


@functools.cache
def fixed_joint_model(family, dim, term_order, dependence):
    """A joint model fitted once to fixed Gaussian-copula data.

    The data has FIXED_NUM_ROWS rows from a Gaussian copula with the
    dependence's correlation, its columns mapped onto the first dim types of
    strategies.BOUNDEDNESS, and every marginal is a Feasible fit.

    Args:
        family: The CopulaFamily.
        dim: The number of variables, from strategies.COPULA_DIMS.
        term_order: The TermOrder of every marginal.
        dependence: The correlation, from strategies.DEPENDENCE.

    Returns:
        MetalogCopula: The fitted model.
    """
    boundedness = strategies.BOUNDEDNESS[:dim]
    correlation = strategies.dependence_correlation(dim, dependence)
    rng = np.random.default_rng(FIXED_DATA_SEED)
    z = rng.multivariate_normal(np.zeros(dim), correlation, size=FIXED_NUM_ROWS)
    data = np.column_stack(
        [strategies.to_support(z[:, j], b) for j, b in enumerate(boundedness)]
    )
    return fit_copula(
        jnp.asarray(data),
        fixed_entries(boundedness, term_order),
        list(strategies.COPULA_VARIABLE_IDS[:dim]),
        family=family,
    )


def joint_models():
    """A fixed joint model of a drawn family, dimension, term order and dependence.

    Returns:
        A strategy of MetalogCopula, each fitted once by fixed_joint_model().
    """
    return st.builds(
        fixed_joint_model,
        strategies.copula_families(),
        st.sampled_from(strategies.COPULA_DIMS),
        st.sampled_from(strategies.TERM_ORDERS),
        st.sampled_from(strategies.DEPENDENCE),
    )


def robustness_model(family):
    """The family's fixed model at the robustness dimension, order and dependence.

    Args:
        family: The CopulaFamily.

    Returns:
        MetalogCopula: The model fixed_joint_model() fits.
    """
    return fixed_joint_model(
        family, ROBUSTNESS_DIM, ROBUSTNESS_ORDER, ROBUSTNESS_DEPENDENCE
    )


def all_types_models():
    """A fixed dimension-4 model, with a marginal of each boundedness type.

    Returns:
        A strategy of MetalogCopula of a drawn family, term order and dependence.
    """
    return st.builds(
        fixed_joint_model,
        strategies.copula_families(),
        st.just(ALL_TYPES_DIM),
        st.sampled_from(strategies.TERM_ORDERS),
        st.sampled_from(strategies.DEPENDENCE),
    )


def fixed_marginals():
    """A marginal of a fixed empirical beta model with one of each boundedness type.

    Returns:
        A strategy of Metalog: the Feasible fits of the fixed dimension-4 data
        in a drawn term order, of a drawn boundedness type.
    """
    model = st.builds(
        fixed_joint_model,
        st.just(CopulaFamily.EMPIRICAL_BETA),
        st.just(ALL_TYPES_DIM),
        st.sampled_from(strategies.TERM_ORDERS),
        st.just(strategies.DEPENDENCE[0]),
    )
    column = st.integers(0, ALL_TYPES_DIM - 1)
    return st.tuples(model, column).map(lambda pair: pair[0].marginals[pair[1]])


@st.composite
def scenarios(draw, model):
    """The model conditioned on a drawn condition its family accepts.

    Args:
        draw: Hypothesis's draw function.
        model: The fitted joint model.

    Returns:
        ConditionalMetalogCopula: The scenario.
    """
    modes = strategies.FAMILY_CONDITION_MODES[model.family]
    condition = draw(strategies.copula_conditions(model.dim, modes))
    return _condition(model, *_condition_arrays(model, condition))


def robustness_datasets():
    """Data for a fresh fit at the robustness dimension, of a drawn dependence.

    Returns:
        A strategy of CopulaDataset at FIXED_NUM_ROWS rows, whose columns have
        the first ROBUSTNESS_DIM types of strategies.BOUNDEDNESS.
    """
    return strategies.copula_datasets(
        num_rows=FIXED_NUM_ROWS,
        boundedness=strategies.BOUNDEDNESS[:ROBUSTNESS_DIM],
    )


def robustness_conditions(family):
    """A condition on ROBUSTNESS_DIM variables that the family accepts.

    Args:
        family: The CopulaFamily.

    Returns:
        A strategy of strategies.CopulaCondition.
    """
    modes = strategies.FAMILY_CONDITION_MODES[family]
    return strategies.copula_conditions(ROBUSTNESS_DIM, modes)


def interior_points(model):
    """NUM_QUERIES fixed points inside the joint model's support.

    Args:
        model: A fitted joint model.

    Returns:
        np.ndarray: The (NUM_QUERIES, d) points, on each variable's scale.
    """
    return _to_variable_scale(model, _interior_uniforms(model.dim)[:NUM_QUERIES])


def queries(interior):
    """Queries the shape of interior, each coordinate any float or the interior one.

    Args:
        interior: The in-support points, any shape.

    Returns:
        A strategy of float64 arrays of interior's shape.
    """
    interior = np.asarray(interior, dtype=np.float64)

    def mix(coordinates):
        drawn = np.array([np.nan if c is None else c for c in coordinates])
        kept = np.array([c is None for c in coordinates])
        return np.where(kept, interior.ravel(), drawn).reshape(interior.shape)

    return st.lists(
        QUERY_COORDINATES, min_size=interior.size, max_size=interior.size
    ).map(mix)


def metalog_outputs(m, values, probabilities):
    """A metalog's evaluations at values and probabilities, and a sample.

    Args:
        m: The metalog.
        values: Values for cdf, sf and d.
        probabilities: Probabilities in (0, 1) for ppf, pdf and logpdf.

    Returns:
        list: The cdf, sf and d at the values, the ppf, pdf and logpdf at the
            probabilities, and NUM_DRAWS draws.
    """
    return [
        *(f(jnp.asarray(values)) for f in (m.cdf, m.sf, m.d)),
        *(f(jnp.asarray(probabilities)) for f in (m.ppf, m.pdf, m.logpdf)),
        m.rvs(draw_params()),
    ]


def joint_outputs(model, points):
    """A joint model's log density, density and cumulative probability, and a sample.

    Args:
        model: The joint model.
        points: The (m, d) query points.

    Returns:
        list: The three evaluations at the points, and NUM_DRAWS draws.
    """
    x = jnp.asarray(points)
    return [model.logpdf(x), model.pdf(x), model.cdf(x), model.rvs(draw_params())]


def scenario_outputs(scenario, points, probabilities):
    """A scenario's evaluations at points and probabilities, and a sample.

    Args:
        scenario: The scenario.
        points: The (m, d) query points.
        probabilities: The (m, d) probabilities for ppf.

    Returns:
        list: The log density, density and cumulative probabilities at the
            points, the quantiles at the probabilities, and NUM_DRAWS draws.
    """
    x = jnp.asarray(points)
    return [
        scenario.logpdf(x),
        scenario.pdf(x),
        scenario.cdf(x),
        scenario.ppf(jnp.asarray(probabilities)),
        scenario.rvs(draw_params()),
    ]


def scenario_probabilities(dim):
    """QUERY_LEVELS in every column, the (NUM_QUERIES, dim) ppf probabilities.

    Args:
        dim: The number of variables d.

    Returns:
        np.ndarray: The probabilities.
    """
    return np.tile(QUERY_LEVELS[:, None], (1, dim))


@functools.cache
def fixed_metalog():
    """A Feasible metalog of fixed gamma data, with a lower bound.

    It has the static fields of the fixed models' second marginal, so it shares
    their compiled functions.

    Returns:
        Metalog: The fitted model.
    """
    x = np.random.default_rng(FIXED_DATA_SEED).gamma(GAMMA_SHAPE, size=FIXED_NUM_ROWS)
    (params,) = fixed_entries(
        (MetalogBoundedness.STRICTLY_LOWER_BOUND,), ROBUSTNESS_ORDER
    )
    data = MetalogInputData.from_values(
        jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
    )
    return fit(data, params)


@functools.cache
def fixed_scenario(family):
    """The family's fixed robustness model, with variable 0 conditioned.

    Variable 0 is EQUAL to its median for the Student-t family, which takes
    exact values only, and in the interval above its median for the empirical
    beta family.

    Args:
        family: The CopulaFamily.

    Returns:
        ConditionalMetalogCopula: The scenario.
    """
    model = robustness_model(family)
    median = float(model.marginals[0].ppf(jnp.asarray(0.5)))
    mode = (
        ConditionMode.EQUAL
        if family == CopulaFamily.STUDENT_T
        else ConditionMode.INTERVAL
    )
    modes = np.array([mode.value, ConditionMode.FREE.value])
    return _condition(
        model, modes, np.array([median, -np.inf]), np.array([np.inf, np.inf])
    )


def fixed_subject_outputs(name):
    """Evaluate and sample one fixed subject of P-X7 and P-X8.

    Args:
        name: A key of FIXED_SUBJECTS.

    Returns:
        list: The subject's outputs, as the *_outputs helpers give them.
    """
    if name == "metalog":
        m = fixed_metalog()
        return metalog_outputs(m, m.ppf(jnp.asarray(QUERY_LEVELS)), QUERY_LEVELS)
    family = FIXED_SUBJECTS[name]
    if name.endswith("scenario"):
        scenario = fixed_scenario(family)
        points = interior_points(scenario.parent)
        probabilities = scenario_probabilities(ROBUSTNESS_DIM)
        return scenario_outputs(scenario, points, probabilities)
    model = robustness_model(family)
    return joint_outputs(model, interior_points(model))


# The fixed subjects of P-X7 and P-X8, each with its copula family (None for a
# metalog)
FIXED_SUBJECTS: Final = {
    "metalog": None,
    "empirical_beta_model": CopulaFamily.EMPIRICAL_BETA,
    "student_t_model": CopulaFamily.STUDENT_T,
    "empirical_beta_scenario": CopulaFamily.EMPIRICAL_BETA,
    "student_t_scenario": CopulaFamily.STUDENT_T,
}


# The subjects P-X8's new processes evaluate: a metalog and a model of each
# family, which keep each process to a few compilations
PROCESS_SUBJECTS: Final = ("metalog", "empirical_beta_model", "student_t_model")


def fixed_digests(names):
    """The digest of each named fixed subject's outputs.

    Args:
        names: Keys of FIXED_SUBJECTS.

    Returns:
        dict[str, str]: Subject name to digest.
    """
    return {name: digest(fixed_subject_outputs(name)) for name in names}


class RobustnessTestCase(parameterized.TestCase):
    """Assertions the robustness properties share."""

    def assert_identical(self, actual, expected, what):
        """Fail unless the two arrays have the same dtype, shape and bytes.

        Args:
            actual: The array to check.
            expected: The array it must equal bit for bit.
            what: What the arrays are, for the message.
        """
        actual, expected = np.asarray(actual), np.asarray(expected)
        same = (
            actual.dtype == expected.dtype
            and actual.shape == expected.shape
            and actual.tobytes() == expected.tobytes()
        )
        self.assertTrue(same, f"{what} differ:\n{actual!r}\n{expected!r}")

    def assert_all_identical(self, actual, expected, what):
        """assert_identical for each pair of two equally long lists of arrays.

        Args:
            actual: The arrays to check.
            expected: The arrays they must equal, in order.
            what: What the arrays are, for the message.
        """
        self.assertLen(actual, len(expected))
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            self.assert_identical(a, b, f"{what}, output {index}")

    def assert_alone_equals_batch(self, function, points, what):
        """Each point alone gives the bits it gives in the batch of all of them.

        Args:
            function: The evaluator, from a batch of points to a result per point.
            points: The batch, one point per leading index.
            what: The evaluator's name, for the message.
        """
        batch = np.asarray(function(jnp.asarray(points)))
        for index, point in enumerate(points):
            alone = function(jnp.asarray(point))
            self.assert_identical(alone, batch[index], f"{what} at point {index}")

    def assert_alone_equals_every_row(self, function, a, what):
        """A vector alone gives the bits of each row of a batch of copies of it.

        Args:
            function: From one vector to a pytree of arrays, batched by jax.vmap.
            a: The vector.
            what: The function's name, for the message.
        """
        alone = jax.tree.leaves(function(jnp.asarray(a)))
        batch = jnp.tile(jnp.asarray(a), (CERTIFICATE_BATCH_SIZE, 1))
        rows = jax.tree.leaves(jax.vmap(function)(batch))
        for row in range(CERTIFICATE_BATCH_SIZE):
            self.assert_all_identical(
                [leaf[row] for leaf in rows], alone, f"{what}, row {row} of a batch"
            )

    def assert_close_to_largest(self, actual, expected, what):
        """Fail unless no entry differs by more than FR-045's share of the largest.

        Args:
            actual: The coefficients in a batch.
            expected: The coefficients alone.
            what: What the coefficients are, for the message.
        """
        actual, expected = np.asarray(actual), np.asarray(expected)
        gap = np.max(np.abs(actual - expected))
        bound = FEASIBLE_COEFFICIENT_TOLERANCE * np.max(np.abs(expected))
        self.assertLessEqual(gap, bound, f"{what}:\n{actual!r}\n{expected!r}")

    def assert_relatively_close(self, actual, expected, what):
        """Fail unless actual is within FR-045's relative tolerance of expected.

        Args:
            actual: The residual sum in a batch.
            expected: The residual sum alone.
            what: What the residual sums are, for the message.
        """
        gap = abs(float(actual) - float(expected))
        bound = FEASIBLE_RESIDUAL_TOLERANCE * abs(float(expected))
        self.assertLessEqual(gap, bound, f"{what}: {actual!r} vs {expected!r}")

    def assert_probabilities(self, cdf, read_nan, what):
        """Every cumulative probability that reads no NaN lies in [0, 1].

        Args:
            cdf: The cumulative probabilities.
            read_nan: Where a coordinate the probability reads is NaN, cdf's shape.
            what: The function's name, for the message.
        """
        cdf = np.asarray(cdf)
        checked = cdf[~read_nan]
        inside = (checked >= 0) & (checked <= 1)
        self.assertTrue(
            np.all(inside), f"{what} outside [0, 1] or NaN: {checked[~inside]!r}"
        )


class SpecialFloatQueryTest(RobustnessTestCase):
    """P-X1: no evaluation raises for a float query; probabilities lie in [0, 1]."""

    @given(m=fixed_marginals(), data=st.data())
    def test_metalog_queries_never_raise(self, m, data):
        """A metalog's cdf, sf and d accept any float; cdf and sf lie in [0, 1].

        Far in a tail the density underflows, and d returns it rather than
        raising (FR-040).
        """
        q = data.draw(queries(np.asarray(m.ppf(jnp.asarray(QUERY_LEVELS)))))

        cdf, sf = m.cdf(jnp.asarray(q)), m.sf(jnp.asarray(q))
        m.d(jnp.asarray(q))

        self.assert_probabilities(cdf, np.isnan(q), "cdf")
        self.assert_probabilities(sf, np.isnan(q), "sf")

    @FEW
    @given(model=joint_models(), data=st.data())
    def test_joint_model_and_scenario_queries_never_raise(self, model, data):
        """logpdf, pdf and cdf accept any floats; every cdf lies in [0, 1].

        A joint model's cdf reads every coordinate of its point, and a
        scenario's per-variable cdf reads its own variable's value only.
        """
        scenario = data.draw(scenarios(model))
        x = jnp.asarray(data.draw(queries(interior_points(model))))
        nan = np.isnan(np.asarray(x))

        model.logpdf(x)
        model.pdf(x)
        cdf = model.cdf(x)
        scenario.logpdf(x)
        scenario.pdf(x)
        scenario_cdf = scenario.cdf(x)

        self.assert_probabilities(cdf, np.any(nan, axis=-1), "joint cdf")
        self.assert_probabilities(scenario_cdf, nan, "scenario cdf")


class UnchangedInputsTest(RobustnessTestCase):
    """P-X4: inputs and saved forms are unchanged by fits, conditions and calls."""

    def assert_arrays_unchanged(self, arrays, saved_bytes):
        """Each read-only array still holds the bytes it held before.

        Args:
            arrays: Name to array.
            saved_bytes: Name to the array's bytes before the calls.
        """
        for name, array in arrays.items():
            self.assertEqual(array.tobytes(), saved_bytes[name], f"{name} changed")

    @FEW
    @given(
        x=strategies.samples(),
        boundedness=st.sampled_from(strategies.BOUNDEDNESS),
        method=st.sampled_from(strategies.FIT_METHODS),
        term_order=st.sampled_from(strategies.TERM_ORDERS),
        data=st.data(),
    )
    def test_metalog_leaves_its_inputs_unchanged(
        self, x, boundedness, method, term_order, data
    ):
        """Fitting, evaluating and sampling a metalog change no input."""
        lower, upper = data.draw(strategies.bounds_around(boundedness, x))
        params = MetalogParameters(
            boundedness=boundedness,
            method=method,
            lower_bound=lower,
            upper_bound=upper,
            num_terms=NUM_TERMS,
            term_order=term_order,
        )
        arrays = {
            "samples": read_only(x),
            "probabilities": read_only(DEFAULT_Y),
            "values": read_only(np.quantile(x, QUERY_LEVELS)),
            "levels": read_only(QUERY_LEVELS),
        }
        saved_bytes = {name: array.tobytes() for name, array in arrays.items()}

        inputs = MetalogInputData.from_values(
            arrays["samples"], arrays["probabilities"], precomputed_quantiles=False
        )
        m = strategies.fit_certified(inputs, params)
        saved = m.dumps()
        metalog_outputs(m, arrays["values"], arrays["levels"])

        self.assert_arrays_unchanged(arrays, saved_bytes)
        self.assertEqual(m.dumps(), saved)

    @FEW
    @given(family=strategies.copula_families(), data=st.data())
    def test_joint_model_and_scenario_leave_their_inputs_unchanged(self, family, data):
        """Fitting, conditioning, evaluating and sampling change no input."""
        dataset = data.draw(robustness_datasets())
        condition = data.draw(robustness_conditions(family))
        entries = fixed_entries(dataset.boundedness, ROBUSTNESS_ORDER)
        ids = list(dataset.variable_ids)
        entries_before = [entry.to_dict() for entry in entries]
        entry_objects, ids_before = list(entries), list(ids)
        arrays = {"data": read_only(dataset.data)}

        model = fit_copula(arrays["data"], entries, ids, family=family)
        modes, lower, upper = _condition_arrays(model, condition)
        arrays |= {
            "modes": read_only(modes, dtype=modes.dtype),
            "lower": read_only(lower),
            "upper": read_only(upper),
            "points": read_only(interior_points(model)),
            "probabilities": read_only(scenario_probabilities(ROBUSTNESS_DIM)),
        }
        saved_bytes = {name: array.tobytes() for name, array in arrays.items()}
        saved = model.dumps()
        joint_outputs(model, arrays["points"])
        scenario = model.condition(arrays["modes"], arrays["lower"], arrays["upper"])
        scenario_saved = scenario.dumps()
        scenario_outputs(scenario, arrays["points"], arrays["probabilities"])

        self.assert_arrays_unchanged(arrays, saved_bytes)
        self.assertEqual([entry.to_dict() for entry in entries], entries_before)
        self.assertTrue(
            all(a is b for a, b in zip(entries, entry_objects, strict=True))
        )
        self.assertEqual(ids, ids_before)
        self.assertEqual(model.dumps(), saved)
        self.assertEqual(scenario.dumps(), scenario_saved)


class RepeatabilityTest(RobustnessTestCase):
    """P-X6: a call made twice, or for one point alone, gives the same bits.

    A Feasible fit alone and in a batch agrees within FR-045's tolerances instead.
    """

    @FEW
    @given(
        inputs=strategies.fit_inputs(),
        term_order=st.sampled_from(strategies.TERM_ORDERS),
    )
    def test_metalog_fits_and_evaluations_repeat(self, inputs, term_order):
        """A metalog fit twice, evaluated twice and point by point, agrees."""
        data, params = inputs
        params = params.replace(term_order=term_order)

        first, second = (strategies.fit_certified(data, params) for _ in range(2))
        values = np.asarray(first.ppf(jnp.asarray(QUERY_LEVELS)))

        self.assertEqual(first.dumps(), second.dumps())
        self.assert_all_identical(
            metalog_outputs(first, values, QUERY_LEVELS),
            metalog_outputs(second, values, QUERY_LEVELS),
            "two fits",
        )
        self.assert_all_identical(
            metalog_outputs(first, values, QUERY_LEVELS),
            metalog_outputs(first, values, QUERY_LEVELS),
            "two evaluations",
        )
        for name in ("cdf", "sf", "d"):
            self.assert_alone_equals_batch(getattr(first, name), values, name)
        for name in ("ppf", "pdf", "logpdf"):
            self.assert_alone_equals_batch(getattr(first, name), QUERY_LEVELS, name)

    @FEW
    @given(family=strategies.copula_families(), data=st.data())
    def test_joint_model_and_scenario_repeat(self, family, data):
        """A joint model and a scenario made twice, and point by point, agree."""
        dataset = data.draw(robustness_datasets())
        condition = data.draw(robustness_conditions(family))
        entries = fixed_entries(dataset.boundedness, ROBUSTNESS_ORDER)
        first, second = (
            fit_copula(
                jnp.asarray(dataset.data),
                entries,
                list(dataset.variable_ids),
                family=family,
            )
            for _ in range(2)
        )
        points = interior_points(first)
        arrays = _condition_arrays(first, condition)
        scenario, again = (_condition(first, *arrays) for _ in range(2))
        probabilities = scenario_probabilities(ROBUSTNESS_DIM)

        self.assertEqual(first.dumps(), second.dumps())
        self.assert_all_identical(
            joint_outputs(first, points), joint_outputs(second, points), "two fits"
        )
        self.assert_all_identical(
            joint_outputs(first, points),
            joint_outputs(first, points),
            "two evaluations",
        )
        for name in ("logpdf", "pdf", "cdf"):
            self.assert_alone_equals_batch(getattr(first, name), points, name)
        self.assertEqual(scenario.dumps(), again.dumps())
        self.assert_all_identical(
            scenario_outputs(scenario, points, probabilities),
            scenario_outputs(again, points, probabilities),
            "two conditionings",
        )
        for name in ("logpdf", "pdf", "cdf"):
            self.assert_alone_equals_batch(
                getattr(scenario, name), points, f"scenario {name}"
            )
        self.assert_alone_equals_batch(scenario.ppf, probabilities, "scenario ppf")

    @FEW
    @given(
        a=strategies.coefficient_vectors(),
        order=st.sampled_from(strategies.TERM_ORDERS),
    )
    @example(a=np.array(REPRO), order=REPRO_ENGINE[1])
    def test_certificate_and_mode_read_the_same_alone_and_in_a_batch(self, a, order):
        """check_feasibility's report and highest_mode alone are their batch rows."""
        engine = get_engine(len(a), order)
        self.assert_alone_equals_every_row(
            lambda row: check_feasibility(engine, row), a, "check_feasibility"
        )
        self.assert_alone_equals_every_row(
            lambda row: highest_mode(engine, row), a, "highest_mode"
        )

    @FEW
    @given(q=feasible_quantiles(), order=st.sampled_from(strategies.TERM_ORDERS))
    @example(q=quantiles_from_hex(PROBE_QUANTILES), order=TermOrder.KEELIN_2016)
    @example(q=quantiles_from_hex(EXCHANGE_QUANTILES), order=TermOrder.KEELIN_2016)
    def test_feasible_fit_agrees_alone_and_in_a_batch(self, q, order):
        """A Feasible fit alone and in a batch agree within FR-045's tolerances.

        fit alone is compared with the dataset's rows of fit_grid, the library's
        batched path, and best_feasible_fit alone, the solver fit runs, with its
        rows under jax.vmap, which also give the residual sums. The verdict and
        the number of exchange iterations are identical.
        """
        y = jnp.asarray(DEFAULT_Y)
        batch = jnp.tile(jnp.asarray(q), (FEASIBLE_BATCH_SIZE, 1))
        params = feasible_params(order)

        def solve(x):
            return best_feasible_fit(x, y, FEASIBLE_NUM_TERMS, order)

        alone = solve(jnp.asarray(q))
        rows = jax.vmap(solve)(batch)
        inputs = MetalogInputData.from_values(
            jnp.asarray(q), y, precomputed_quantiles=True
        )
        model = fit(inputs, params)
        grid = fit_grid(batch, y, params)

        for row in range(FEASIBLE_BATCH_SIZE):
            where = f"row {row} of a batch"
            self.assert_close_to_largest(
                grid.metalog.a[row], model.a, f"fit_grid's coefficients, {where}"
            )
            for name in ("a_star", "a_ols"):
                self.assert_close_to_largest(
                    getattr(rows, name)[row], getattr(alone, name), f"{name}, {where}"
                )
            for name in ("rss_star", "rss_ols"):
                self.assert_relatively_close(
                    getattr(rows, name)[row], getattr(alone, name), f"{name}, {where}"
                )
            self.assertEqual(bool(rows.feasible[row]), bool(alone.feasible), where)
            self.assertEqual(bool(grid.feasible[row]), bool(alone.feasible), where)
            self.assertEqual(int(rows.iterations[row]), int(alone.iterations), where)
            self.assertEqual(int(grid.iterations[row]), int(alone.iterations), where)


class ThreadsTest(RobustnessTestCase):
    """P-X7: four threads on one model give the results one thread gives."""

    @parameterized.named_parameters(*((name, name) for name in FIXED_SUBJECTS))
    def test_four_threads_on_one_model_agree(self, name):
        """Four threads evaluate and sample one fixed subject at once."""
        expected = digest(fixed_subject_outputs(name))
        barrier = threading.Barrier(NUM_THREADS, timeout=PROCESS_TIMEOUT_SECONDS)

        def outputs_digest(_):
            barrier.wait()
            return digest(fixed_subject_outputs(name))

        with ThreadPoolExecutor(NUM_THREADS) as pool:
            digests = list(pool.map(outputs_digest, range(NUM_THREADS)))

        self.assertEqual(digests, [expected] * NUM_THREADS)


class NewProcessTest(RobustnessTestCase):
    """P-X8: two new processes with different hash seeds agree."""

    def test_two_processes_with_different_hash_seeds_agree(self):
        """Each process prints the fixed subjects' digests; they are identical."""
        processes = [
            subprocess.Popen(
                [sys.executable, "-c", DIGEST_SCRIPT],
                cwd=REPOSITORY_ROOT,
                env=os.environ | {"PYTHONHASHSEED": seed},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for seed in HASH_SEEDS
        ]
        printed = []
        try:
            for process in processes:
                stdout, stderr = process.communicate(timeout=PROCESS_TIMEOUT_SECONDS)
                self.assertEqual(process.returncode, 0, stderr)
                printed.append(json.loads(stdout.splitlines()[-1]))
        finally:
            for process in processes:
                process.kill()

        self.assertEqual(set(printed[0]), set(PROCESS_SUBJECTS))
        self.assertEqual(printed[0], printed[1])


class RoundTripTest(RobustnessTestCase):
    """P-X5: saving, loading and saving again give the same text and outputs."""

    def assert_round_trip(self, subject, loader, outputs):
        """The subject survives a save and a load, and a flatten and unflatten.

        The unflattened subject saves the subject's text, so loading it is
        loading the subject's text, which is checked once.

        Args:
            subject: A metalog, a joint model or a scenario.
            loader: The class whose ``loads`` reads the subject's text.
            outputs: Maps a subject of that kind to its list of outputs.
        """
        text = subject.dumps()
        expected = outputs(subject)
        leaves, treedef = jax.tree_util.tree_flatten(subject)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        loaded = loader.loads(text)

        self.assertEqual(rebuilt.dumps(), text)
        self.assert_all_identical(outputs(rebuilt), expected, "after unflatten")
        self.assertEqual(loaded.dumps(), text)
        self.assert_all_identical(outputs(loaded), expected, "after a load")

    @FEW
    @given(m=strategies.ordered_fitted_metalogs())
    def test_metalog_round_trip(self, m):
        """A fitted metalog of any boundedness and term order survives a round trip."""
        values = np.asarray(m.ppf(jnp.asarray(QUERY_LEVELS)))

        self.assert_round_trip(
            m, Metalog, lambda s: metalog_outputs(s, values, QUERY_LEVELS)
        )

    @FEW
    @given(triplet=strategies.spt_triplets(feasible=True))
    def test_three_quantile_metalog_round_trip(self, triplet):
        """A three-quantile metalog of any boundedness survives a round trip."""
        q, params = triplet
        m = fit_spt_metalog(jnp.asarray(q), params, precomputed_quantiles=True)
        values = np.asarray(m.ppf(jnp.asarray(QUERY_LEVELS)))

        self.assert_round_trip(
            m, SPTMetalog, lambda s: metalog_outputs(s, values, QUERY_LEVELS)
        )

    @FEW
    @given(model=all_types_models(), data=st.data())
    def test_joint_model_and_scenario_round_trip(self, model, data):
        """A joint model and a scenario of it survive a round trip."""
        scenario = data.draw(scenarios(model))
        points = interior_points(model)
        probabilities = scenario_probabilities(model.dim)

        self.assert_round_trip(model, MetalogCopula, lambda s: joint_outputs(s, points))
        self.assert_round_trip(
            scenario,
            ConditionalMetalogCopula,
            lambda s: scenario_outputs(s, points, probabilities),
        )


class ProcessState(NamedTuple):
    """What a save or a load must leave as it was (FR-046).

    Attributes:
        files: Each file under the watched folder, by relative path, with its
            bytes and modification time in nanoseconds.
        temporary_entries: The entries of the redirected temporary folder.
        descriptors: The process's open file descriptors.
        threads: The identities of the process's threads.
        working_directory: The working directory.
        environment: The environment variables.
        warning_filters: The warning filters, in order.
        numpy_random_state: NumPy's global random state, as bytes.
        random_state: The random module's global state.
    """

    files: dict
    temporary_entries: tuple
    descriptors: frozenset
    threads: frozenset
    working_directory: str
    environment: dict
    warning_filters: tuple
    numpy_random_state: bytes
    random_state: tuple


def process_state(folder, temporary):
    """Snapshot the state a save or a load must leave as it was.

    Args:
        folder: The folder whose files are watched, recursively.
        temporary: The folder the process's temporary files would go to.

    Returns:
        ProcessState: The snapshot.
    """
    files = {
        path.relative_to(folder).as_posix(): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }
    name, keys, position, has_gauss, cached = np.random.get_state()
    numpy_state = f"{name}{position}{has_gauss}{cached}".encode() + keys.tobytes()
    return ProcessState(
        files=files,
        temporary_entries=tuple(sorted(os.listdir(temporary))),
        descriptors=frozenset(os.listdir(OPEN_DESCRIPTORS)),
        threads=frozenset(thread.ident for thread in threading.enumerate()),
        working_directory=os.getcwd(),
        environment=dict(os.environ),
        warning_filters=tuple(warnings.filters),
        numpy_random_state=numpy_state,
        random_state=random.getstate(),
    )


def fixed_subject(name):
    """A fixed subject of P-X7, and the class whose ``load`` reads it.

    Args:
        name: A key of FIXED_SUBJECTS.

    Returns:
        tuple: The metalog, joint model or scenario, and its loader class.
    """
    family = FIXED_SUBJECTS[name]
    if family is None:
        return fixed_metalog(), Metalog
    if name.endswith("scenario"):
        return fixed_scenario(family), ConditionalMetalogCopula
    return fixed_joint_model(family, 2, TermOrder.METALOG_2, 0.8), MetalogCopula


class SaveAndLoadSideEffectsTest(RobustnessTestCase):
    """P-X9: saving and loading change the named file and nothing else."""

    @FEW
    @given(
        name=st.sampled_from(tuple(FIXED_SUBJECTS)),
        file_name=st.sampled_from(SAVED_FILE_NAMES),
        overwrite=st.booleans(),
    )
    def test_save_and_load_change_only_the_named_file(self, name, file_name, overwrite):
        """A save writes the named file, a load reads it, and nothing else changes."""
        subject, loader = fixed_subject(name)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            folder, temporary = root / "models", root / "temporary"
            (folder / "nested").mkdir(parents=True)
            temporary.mkdir()
            (folder / "neighbour.json").write_text("{}", encoding="utf-8")
            (folder / "nested" / "note.txt").write_text("kept", encoding="utf-8")
            target = folder / file_name
            if overwrite:
                target.write_text("an older file", encoding="utf-8")
            # A first save and load compiles, and starts any thread JAX keeps
            subject.save(root / "warm-up.json")
            loader.load(root / "warm-up.json")
            redirected = {variable: str(temporary) for variable in TEMPORARY_VARIABLES}
            with (
                mock.patch.dict(os.environ, redirected),
                mock.patch.object(tempfile, "tempdir", str(temporary)),
            ):
                before = process_state(folder, temporary)
                subject.save(target)
                saved = process_state(folder, temporary)
                loaded = loader.load(target)
                after = process_state(folder, temporary)

        written, _ = saved.files[file_name]
        self.assertEqual(written.decode("utf-8"), subject.dumps())
        self.assertEqual(
            saved.files, before.files | {file_name: saved.files[file_name]}
        )
        self.assertEqual(saved._replace(files=before.files), before)
        self.assertEqual(after, saved)
        self.assertEmpty(after.temporary_entries)
        self.assertEqual(loaded.dumps(), subject.dumps())


# P-X2's fixed marginal mixes: the four boundedness types at dimension 4, and
# two pairs that cover them again at dimension 2, so the functions compile
# once per mix, family and term order.
_NAN_MIXES = (
    strategies.BOUNDEDNESS,
    strategies.BOUNDEDNESS[:2],
    strategies.BOUNDEDNESS[2:],
)
_NAN_DATASETS = st.sampled_from(_NAN_MIXES).flatmap(
    lambda mix: strategies.copula_datasets(num_rows=_FIXED_NUM_ROWS, boundedness=mix)
)

# Query rows per example; one count bounds compilation
_NUM_QUERY_ROWS = 16

# The floating-point values FR-040 names, drawn often so that each meets the
# others in one row: NaN, the infinities, the largest finite and the smallest
# subnormal numbers, and 0
_LARGEST = float(np.finfo(np.float64).max)
_SUBNORMAL = float(np.finfo(np.float64).smallest_subnormal)
_SPECIAL_VALUES = (
    float("nan"),
    float("inf"),
    -float("inf"),
    _LARGEST,
    -_LARGEST,
    _SUBNORMAL,
    -_SUBNORMAL,
    0.0,
)
# Copula-scale levels of the points inside every support, mapped onto each
# variable's scale by its marginal
_INTERIOR_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)

# A query entry is (is_level, value): a copula-scale level to map, or a float
# used as it is, on the variables' scale or the copula scale alike
_QUERY_ENTRIES = st.one_of(
    st.floats().map(lambda value: (False, value)),
    st.sampled_from(_SPECIAL_VALUES).map(lambda value: (False, value)),
    st.sampled_from(_INTERIOR_LEVELS).map(lambda level: (True, level)),
)


def _queries(entries, model, dim):
    """The (m, d) queries on the variables' scale and on the copula scale.

    Args:
        entries: m * d (is_level, value) pairs, row by row.
        model: The fitted model whose marginals map the levels.
        dim: The number of variables d.

    Returns:
        tuple[np.ndarray, np.ndarray]: The values, with each level mapped by
        its column's marginal, and the uniforms, with each level as it is.
    """
    is_level = np.array([level for level, _ in entries]).reshape(-1, dim)
    raw = np.array([value for _, value in entries]).reshape(-1, dim)
    mapped = np.column_stack(
        [
            np.asarray(
                marginal.ppf(jnp.asarray(np.where(is_level[:, j], raw[:, j], 0.5)))
            )
            for j, marginal in enumerate(model.marginals)
        ]
    )
    return np.where(is_level, mapped, raw), raw


def _assert_nan_exactly_where_read(results, read_nan):
    """Each result is NaN exactly where read_nan is, and no cdf leaves [0, 1].

    Args:
        results: (name, values) pairs; a name ending in "cdf" is a cumulative
            probability.
        read_nan: Whether a coordinate each result reads is NaN, keyed by name.
    """
    for name, values in results:
        values = np.asarray(values)
        np.testing.assert_array_equal(np.isnan(values), read_nan[name], err_msg=name)
        if name.endswith("cdf"):
            probabilities = values[~np.isnan(values)]
            outside = probabilities[(probabilities < 0.0) | (probabilities > 1.0)]
            np.testing.assert_array_equal(outside, [], err_msg=f"{name} outside [0, 1]")


class NanCoordinateTest(parameterized.TestCase):
    """P-X2: a NaN reaches exactly the results that read it."""

    @FEW
    @given(dataset=_NAN_DATASETS, family=strategies.copula_families(), data=st.data())
    def test_result_is_nan_exactly_where_a_read_coordinate_is_nan(
        self, dataset, family, data
    ):
        """Joint and scenario results are NaN exactly where they read a NaN."""
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        dim = len(dataset.boundedness)
        size = _NUM_QUERY_ROWS * dim
        entries = data.draw(
            st.lists(_QUERY_ENTRIES, min_size=size, max_size=size), label="query"
        )
        x, u = _queries(entries, model, dim)
        condition = data.draw(
            strategies.copula_conditions(
                dim, strategies.FAMILY_CONDITION_MODES[family]
            ),
            label="condition",
        )
        scenario = _condition(model, *_condition_arrays(model, condition))
        any_nan = np.isnan(x).any(axis=-1)
        any_uniform_nan = np.isnan(u).any(axis=-1)
        read = np.asarray(scenario.modes) != ConditionMode.EQUAL.value
        scenario_nan = (np.isnan(x) & read).any(axis=-1)
        x, u = jnp.asarray(x), jnp.asarray(u)
        _assert_nan_exactly_where_read(
            (
                ("logpdf", model.logpdf(x)),
                ("pdf", model.pdf(x)),
                ("cdf", model.cdf(x)),
                ("copula_logpdf", model.copula_logpdf(u)),
                ("copula_pdf", model.copula_pdf(u)),
                ("copula_cdf", model.copula_cdf(u)),
                ("scenario_logpdf", scenario.logpdf(x)),
                ("scenario_pdf", scenario.pdf(x)),
                ("scenario_cdf", scenario.cdf(x)),
            ),
            {
                "logpdf": any_nan,
                "pdf": any_nan,
                "cdf": any_nan,
                "copula_logpdf": any_uniform_nan,
                "copula_pdf": any_uniform_nan,
                "copula_cdf": any_uniform_nan,
                "scenario_logpdf": scenario_nan,
                "scenario_pdf": scenario_nan,
                "scenario_cdf": np.isnan(np.asarray(x)),
            },
        )


if __name__ == "__main__":
    absltest.main()
