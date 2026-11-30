# Copyright: Travis Jefferies 2026
"""The sample stores, built once per test class in a temporary directory."""

import tempfile
from pathlib import Path

from absl.testing import absltest

from benchmarks.real_world.data import reader, sample


class SampleStores(absltest.TestCase):
    """A base class whose tests share ``dense_sample`` and ``ragged_sample``.

    Attributes:
        root: The directory standing in for the transformed volume.
        dense: The open dense store.
        ragged: The open ragged store.
    """

    root: Path
    dense: object
    ragged: object

    @classmethod
    def setUpClass(cls) -> None:
        """Write both stores, and open them."""
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.dense = reader.open_store(sample.write_dense_sample(cls.root))
        cls.ragged = reader.open_store(sample.write_ragged_sample(cls.root))

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the stores."""
        cls._tmp.cleanup()
        super().tearDownClass()
