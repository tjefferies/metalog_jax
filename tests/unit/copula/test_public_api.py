# Copyright: Travis Jefferies 2026
"""Tests for the public surface of metalog_jax.copula.

The copula package is opt-in: ``import metalog_jax`` must not load it, so the
existing library keeps its import cost and behavior. Importing it explicitly
must work, and it must export exactly the names of the public API. The plotting
modules are opt-in in the same way: importing the copula package must not load
them, because only the ``plot`` methods import them, when they are called.
"""

import subprocess
import sys

from absl.testing import absltest

import metalog_jax.copula

_PLOTTING_MODULES = (
    "metalog_jax.copula.plot",
    "metalog_jax.copula._plot_kernels",
    "metalog_jax.copula._bivariate_t",
    "metalog_jax.copula._figures",
)


def _modules_loaded_by(statement: str) -> frozenset[str]:
    """Return the modules a fresh interpreter has loaded after a statement.

    Args:
        statement: The Python statement to run, such as ``import metalog_jax``.

    Returns:
        The names in ``sys.modules`` once the statement has run.
    """
    code = f"import sys; {statement}; print('\\n'.join(sys.modules))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return frozenset(result.stdout.split())


class ImportIsolationTest(absltest.TestCase):
    """Tests that the copula package and its plotting load only on request."""

    def test_importing_metalog_jax_does_not_load_copula(self):
        """A fresh interpreter importing metalog_jax loads no copula module."""
        loaded = _modules_loaded_by("import metalog_jax")

        copula_modules = sorted(
            name
            for name in loaded
            if name == "metalog_jax.copula" or name.startswith("metalog_jax.copula.")
        )
        self.assertIn("metalog_jax", loaded)
        self.assertEqual(copula_modules, [])

    def test_importing_copula_does_not_load_the_plotting_modules(self):
        """A fresh interpreter importing the copula loads no plotting module."""
        loaded = _modules_loaded_by("import metalog_jax.copula")

        self.assertIn("metalog_jax.copula", loaded)
        self.assertEqual(sorted(loaded.intersection(_PLOTTING_MODULES)), [])


_EXPECTED_EXPORTS = (
    "ConditionMode",
    "ConditionalMetalogCopula",
    "CopulaFamily",
    "CopulaPlotOptions",
    "CopulaPlotScale",
    "DegreesOfFreedomMethod",
    "DependenceEstimator",
    "EmpiricalBetaConditionalMetalogCopula",
    "EmpiricalBetaMetalogCopula",
    "MetalogCopula",
    "StudentTConditionalMetalogCopula",
    "StudentTMetalogCopula",
    "fit_copula",
)


class PublicApiTest(absltest.TestCase):
    """Tests the names metalog_jax.copula exports."""

    def test_all_lists_exactly_the_contract_names(self):
        """__all__ names the fit function, the models and the enums, once each."""
        self.assertCountEqual(metalog_jax.copula.__all__, _EXPECTED_EXPORTS)

    def test_all_is_a_list_of_existing_attributes(self):
        """__all__ is a list, and every name in it is a package attribute."""
        exported = metalog_jax.copula.__all__

        self.assertIsInstance(exported, list)
        for name in exported:
            with self.subTest(name=name):
                self.assertTrue(hasattr(metalog_jax.copula, name))


if __name__ == "__main__":
    absltest.main()
