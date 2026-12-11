# Copyright: Travis Jefferies 2026
"""Tests for the public surface of metalog_jax.copula.

The copula package is opt-in: ``import metalog_jax`` must not load it, so the
existing library keeps its import cost and behavior. Importing it explicitly
must work, and every name it exports must exist.
"""

import subprocess
import sys

from absl.testing import absltest

import metalog_jax.copula


class ImportIsolationTest(absltest.TestCase):
    """Tests that the copula package loads only when imported explicitly."""

    def test_importing_metalog_jax_does_not_load_copula(self):
        """A fresh interpreter importing metalog_jax leaves copula unloaded."""
        code = (
            "import sys; import metalog_jax; print('metalog_jax.copula' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(result.stdout.strip(), "False")


class PublicApiTest(absltest.TestCase):
    """Tests the names metalog_jax.copula exports."""

    def test_all_is_a_list_of_existing_attributes(self):
        """__all__ is a list, and every name in it is a package attribute."""
        exported = metalog_jax.copula.__all__

        self.assertIsInstance(exported, list)
        for name in exported:
            with self.subTest(name=name):
                self.assertTrue(hasattr(metalog_jax.copula, name))


if __name__ == "__main__":
    absltest.main()
