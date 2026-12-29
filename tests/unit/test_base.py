"""Unit tests for the Metalog JAX base module.

This module contains comprehensive tests for base classes, enumerations, and
dataclasses in the metalog_jax.base module, using parameterized testing to validate
behavior across various configurations and edge cases.
"""
# Copyright: Travis Jefferies 2026

from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
    SPTMetalogParameters,
)
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import Metalog, SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import (
    DEFAULT_Y,
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
)


class MetalogBoundednessTest(parameterized.TestCase):
    """Test suite for the MetalogBoundedness enumeration.

    Tests the enumeration values and properties defined in metalog_jax.base
    to ensure correct representation of metalog distribution boundedness types.
    """

    @parameterized.named_parameters(
        {
            "testcase_name": "unbounded",
            "boundedness": MetalogBoundedness.UNBOUNDED,
            "expected_value": 1,
        },
        {
            "testcase_name": "strictly_lower_bound",
            "boundedness": MetalogBoundedness.STRICTLY_LOWER_BOUND,
            "expected_value": 2,
        },
        {
            "testcase_name": "strictly_upper_bound",
            "boundedness": MetalogBoundedness.STRICTLY_UPPER_BOUND,
            "expected_value": 3,
        },
        {
            "testcase_name": "bounded",
            "boundedness": MetalogBoundedness.BOUNDED,
            "expected_value": 4,
        },
    )
    def test_enum_values(self, boundedness, expected_value):
        """Test that enum members have correct integer values.

        Args:
            boundedness: MetalogBoundedness enum member to test.
            expected_value: Expected integer value of the enum member.
        """
        self.assertEqual(boundedness.value, expected_value)

    def test_enum_member_count(self):
        """Test that the enum has exactly four members."""
        self.assertEqual(len(MetalogBoundedness), 4)

    @parameterized.named_parameters(
        {
            "testcase_name": "unbounded_from_value",
            "value": 1,
            "expected": MetalogBoundedness.UNBOUNDED,
        },
        {
            "testcase_name": "strictly_lower_from_value",
            "value": 2,
            "expected": MetalogBoundedness.STRICTLY_LOWER_BOUND,
        },
        {
            "testcase_name": "strictly_upper_from_value",
            "value": 3,
            "expected": MetalogBoundedness.STRICTLY_UPPER_BOUND,
        },
        {
            "testcase_name": "bounded_from_value",
            "value": 4,
            "expected": MetalogBoundedness.BOUNDED,
        },
    )
    def test_enum_from_value(self, value, expected):
        """Test that enum members can be constructed from their integer values.

        Args:
            value: Integer value to construct enum from.
            expected: Expected enum member.
        """
        self.assertEqual(MetalogBoundedness(value), expected)

    def test_int_enum_type(self):
        """Test that enum members are instances of int."""
        self.assertIsInstance(MetalogBoundedness.UNBOUNDED, int)
        self.assertIsInstance(MetalogBoundedness.STRICTLY_LOWER_BOUND, int)
        self.assertIsInstance(MetalogBoundedness.STRICTLY_UPPER_BOUND, int)
        self.assertIsInstance(MetalogBoundedness.BOUNDED, int)


class MetalogParametersTest(parameterized.TestCase):
    """Test suite for the MetalogParameters dataclass.

    Tests the creation and validation of metalog distribution configuration
    parameters defined in metalog_jax.base.
    """

    @parameterized.named_parameters(
        {
            "testcase_name": "unbounded_params",
            "boundedness": MetalogBoundedness.UNBOUNDED,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
            "num_terms": 3,
        },
        {
            "testcase_name": "strictly_lower_bound_params",
            "boundedness": MetalogBoundedness.STRICTLY_LOWER_BOUND,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
            "num_terms": 5,
        },
        {
            "testcase_name": "strictly_upper_bound_params",
            "boundedness": MetalogBoundedness.STRICTLY_UPPER_BOUND,
            "lower_bound": 0.0,
            "upper_bound": 10.0,
            "num_terms": 7,
        },
        {
            "testcase_name": "bounded_params",
            "boundedness": MetalogBoundedness.BOUNDED,
            "lower_bound": -5.0,
            "upper_bound": 5.0,
            "num_terms": 9,
        },
        {
            "testcase_name": "large_num_terms",
            "boundedness": MetalogBoundedness.UNBOUNDED,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
            "num_terms": 20,
        },
    )
    def test_metalog_params_creation(
        self, boundedness, lower_bound, upper_bound, num_terms
    ):
        """Test that MetalogParameters can be created with valid values.

        Args:
            boundedness: Type of boundedness for the distribution.
            lower_bound: Lower bound value.
            upper_bound: Upper bound value.
            num_terms: Number of metalog terms.
        """
        params = MetalogParameters(
            boundedness=boundedness,
            method=MetalogFitMethod.OLS,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            num_terms=num_terms,
        )
        self.assertEqual(params.boundedness, boundedness)
        self.assertEqual(params.method, MetalogFitMethod.OLS)
        self.assertEqual(params.lower_bound, lower_bound)
        self.assertEqual(params.upper_bound, upper_bound)
        self.assertEqual(params.num_terms, num_terms)

    def test_metalog_params_immutability(self):
        """Test that MetalogParameters instances are immutable (frozen dataclass)."""
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=3,
        )
        with self.assertRaises((AttributeError, TypeError)):
            params.num_terms = 5


class MetalogParametersValidationTest(parameterized.TestCase):
    """Regression tests: parameters that can't describe a metalog raise.

    They used to be accepted: fit then fitted three coefficients for fewer than 2
    terms, fitted an empty support, or failed with a misleading density error.
    """

    BOUNDED_PARAMS = MetalogParameters(
        boundedness=MetalogBoundedness.BOUNDED,
        method=MetalogFitMethod.OLS,
        lower_bound=0.0,
        upper_bound=10.0,
        num_terms=3,
    )

    def _params(self, boundedness=MetalogBoundedness.UNBOUNDED, **overrides):
        """MetalogParameters with valid defaults, and the given fields replaced."""
        fields = {
            "method": MetalogFitMethod.OLS,
            "lower_bound": 0.0,
            "upper_bound": 10.0,
            "num_terms": 5,
            **overrides,
        }
        return MetalogParameters(boundedness=boundedness, **fields)

    @parameterized.parameters(1, 0, -3)
    def test_rejects_fewer_than_two_terms(self, num_terms):
        """num_terms below 2 raises; a 1-term metalog is a constant."""
        with self.assertRaisesRegex(
            ValueError, f"num_terms must be an integer from 2 to 30, got {num_terms}"
        ):
            self._params(num_terms=num_terms)

    @parameterized.parameters(5.0, True, "5", None)
    def test_rejects_non_integer_terms(self, num_terms):
        """A float, bool, string or None num_terms raises."""
        with self.assertRaisesRegex(ValueError, "num_terms must be an integer"):
            self._params(num_terms=num_terms)

    @parameterized.parameters(2, np.int64(5), 30)
    def test_accepts_integer_terms(self, num_terms):
        """Python and NumPy integers of at least 2 are accepted."""
        self.assertEqual(self._params(num_terms=num_terms).num_terms, num_terms)

    @parameterized.named_parameters(
        ("reversed", 20.0, 0.0),
        ("equal", 5.0, 5.0),
        ("integers", 3, 1),
        ("numpy_scalars", np.float64(2.0), np.float64(1.0)),
        ("one_of_a_numpy_batch", np.array([0.0, 5.0]), np.array([1.0, 5.0])),
    )
    def test_bounded_rejects_lower_at_or_above_upper(self, lower_bound, upper_bound):
        """BOUNDED raises unless lower_bound < upper_bound."""
        with self.assertRaisesRegex(
            ValueError, "BOUNDED needs lower_bound < upper_bound"
        ):
            self._params(
                MetalogBoundedness.BOUNDED,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
            )

    @parameterized.product(
        case=(
            (MetalogBoundedness.STRICTLY_LOWER_BOUND, "lower_bound"),
            (MetalogBoundedness.STRICTLY_UPPER_BOUND, "upper_bound"),
            (MetalogBoundedness.BOUNDED, "lower_bound"),
            (MetalogBoundedness.BOUNDED, "upper_bound"),
        ),
        value=(-np.inf, np.inf, np.nan),
    )
    def test_rejects_a_non_finite_bound_the_type_uses(self, case, value):
        """An infinite or NaN bound raises when the boundedness type uses it."""
        boundedness, name = case
        with self.assertRaisesRegex(
            ValueError, f"{boundedness.name} needs a finite {name}, got {value}"
        ):
            self._params(boundedness, **{name: value})

    @parameterized.named_parameters(
        ("unbounded_nan", MetalogBoundedness.UNBOUNDED, np.nan, np.nan),
        ("unbounded_reversed", MetalogBoundedness.UNBOUNDED, 20.0, 0.0),
        (
            "lower_bound_type_upper_inf",
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            0.0,
            np.inf,
        ),
        (
            "lower_bound_type_upper_below",
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            5.0,
            0.0,
        ),
        (
            "upper_bound_type_lower_nan",
            MetalogBoundedness.STRICTLY_UPPER_BOUND,
            np.nan,
            10.0,
        ),
    )
    def test_ignores_bounds_the_type_does_not_use(
        self, boundedness, lower_bound, upper_bound
    ):
        """Bounds a type doesn't use aren't checked, so saved models still load."""
        params = self._params(
            boundedness, lower_bound=lower_bound, upper_bound=upper_bound
        )
        self.assertEqual(params.boundedness, boundedness)

    @parameterized.named_parameters(
        ("reversed", {"lower_bound": 20.0, "upper_bound": 0.0}, "lower_bound <"),
        ("nan", {"lower_bound": np.nan}, "finite lower_bound"),
    )
    def test_spt_parameters_share_the_bound_checks(self, overrides, message):
        """SPTMetalogParameters checks its bounds the same way."""
        fields = {"lower_bound": 0.0, "upper_bound": 10.0, "alpha": 0.1, **overrides}
        with self.assertRaisesRegex(ValueError, message):
            SPTMetalogParameters(boundedness=MetalogBoundedness.BOUNDED, **fields)

    def test_from_dict_rejects_invalid_values(self):
        """Loading saved parameters with an invalid term count raises."""
        saved = {**self.BOUNDED_PARAMS.to_dict(), "num_terms": 1}
        with self.assertRaisesRegex(ValueError, "num_terms must be an integer"):
            MetalogParameters.from_dict(saved)

    def test_transforms_rebuild_parameters_unchecked(self):
        """Pytree transforms that rebuild parameters with non-bound leaves work.

        Unflattening re-runs __post_init__ with whatever the transform put in the
        leaves, so only Python and NumPy numbers are checked.
        """
        params = self.BOUNDED_PARAMS
        for name, rebuild in {
            "tree.map to None": lambda p: jax.tree.map(lambda _: None, p),
            "eval_shape": lambda p: jax.eval_shape(lambda q: q, p),
            "zeros_like": lambda p: jax.tree.map(jnp.zeros_like, p),
            "jit": jax.jit(lambda p: p),
            "stack": lambda p: jax.tree.map(lambda *xs: jnp.stack(xs), p, p),
        }.items():
            with self.subTest(name):
                self.assertEqual(rebuild(params).boundedness, params.boundedness)

    def test_gradient_with_respect_to_bounds(self):
        """jax.grad returns parameters whose bounds are gradients, in any order."""
        m = Metalog(metalog_params=self.BOUNDED_PARAMS, a=jnp.array([0.0, 1.0, 0.0]))

        grads = jax.grad(lambda model: model.ppf(jnp.array(0.1)))(m).metalog_params

        # M(y) = ln(y / (1 - y)) makes Q(y) = (1 - y) L + y U, so at y = 0.1 the
        # lower bound's gradient is the larger, which a bound check would reject
        np.testing.assert_allclose(grads.lower_bound, 0.9, rtol=1e-12)
        np.testing.assert_allclose(grads.upper_bound, 0.1, rtol=1e-12)


class MetalogBaseSaveTest(parameterized.TestCase):
    """Test suite for the MetalogBase.save method.

    Tests the save functionality defined in metalog_jax.base.MetalogBase to ensure
    metalog distributions can be properly serialized to JSON files.
    """

    @parameterized.named_parameters(
        {
            "testcase_name": "unbounded_3_terms",
            "boundedness": MetalogBoundedness.UNBOUNDED,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
            "num_terms": 3,
            "coefficients": [1.0, 2.0, 3.0],
        },
        {
            "testcase_name": "strictly_lower_5_terms",
            "boundedness": MetalogBoundedness.STRICTLY_LOWER_BOUND,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 5.0,
            "upper_bound": 0.0,
            "num_terms": 5,
            "coefficients": [0.5, 1.5, 2.5, 3.5, 4.5],
        },
        {
            "testcase_name": "strictly_upper_4_terms",
            "boundedness": MetalogBoundedness.STRICTLY_UPPER_BOUND,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "num_terms": 4,
            "coefficients": [10.0, 20.0, 30.0, 40.0],
        },
        {
            "testcase_name": "bounded_7_terms",
            "boundedness": MetalogBoundedness.BOUNDED,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": -10.0,
            "upper_bound": 10.0,
            "num_terms": 7,
            "coefficients": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        },
    )
    def test_save_creates_file(
        self, boundedness, method, lower_bound, upper_bound, num_terms, coefficients
    ):
        """Test that MetalogBase.save creates a JSON file with correct content.

        Args:
            boundedness: Type of boundedness for the distribution.
            method: Fitting method used.
            lower_bound: Lower bound value.
            upper_bound: Upper bound value.
            num_terms: Number of metalog terms.
            coefficients: Coefficient vector for the distribution.
        """
        import json
        import tempfile
        from pathlib import Path

        # Create temporary directory
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create MetalogParameters
            params = MetalogParameters(
                boundedness=boundedness,
                method=method,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                num_terms=num_terms,
            )

            # Create Metalog with test coefficients
            results = Metalog(
                metalog_params=params,
                a=jnp.array(coefficients),
            )

            # Save to temporary file
            save_path = Path(tmpdir) / "test_metalog.json"
            results.save(save_path)

            # Verify file exists
            self.assertTrue(save_path.exists())

            # Load and verify content
            with open(save_path) as f:
                loaded_data = json.load(f)

            # Check that JSON has expected structure
            self.assertIn("a", loaded_data)
            self.assertIn("metalog_params", loaded_data)

            # Verify parameters are saved correctly
            self.assertEqual(loaded_data["metalog_params"]["boundedness"], boundedness)
            self.assertEqual(loaded_data["metalog_params"]["method"], method)
            self.assertEqual(loaded_data["metalog_params"]["lower_bound"], lower_bound)
            self.assertEqual(loaded_data["metalog_params"]["upper_bound"], upper_bound)
            self.assertEqual(loaded_data["metalog_params"]["num_terms"], num_terms)

            # Verify coefficients are saved correctly
            np.testing.assert_array_almost_equal(loaded_data["a"], coefficients)

    def test_save_overwrites_existing_file(self):
        """Test that MetalogBase.save overwrites an existing file."""
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_metalog.json"

            # Create first Metalog and save
            params1 = MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.OLS,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=3,
            )
            results1 = Metalog(
                metalog_params=params1,
                a=jnp.array([1.0, 2.0, 3.0]),
            )
            results1.save(save_path)

            # Create second Metalog with different values and save to same path
            params2 = MetalogParameters(
                boundedness=MetalogBoundedness.BOUNDED,
                method=MetalogFitMethod.Lasso,
                lower_bound=-5.0,
                upper_bound=5.0,
                num_terms=5,
            )
            results2 = Metalog(
                metalog_params=params2,
                a=jnp.array([5.0, 6.0, 7.0, 8.0, 9.0]),
            )
            results2.save(save_path)

            # Load and verify the file contains the second set of values
            with open(save_path) as f:
                loaded_data = json.load(f)

            self.assertEqual(
                loaded_data["metalog_params"]["boundedness"], MetalogBoundedness.BOUNDED
            )
            self.assertEqual(
                loaded_data["metalog_params"]["method"], MetalogFitMethod.Lasso
            )
            np.testing.assert_array_almost_equal(
                loaded_data["a"], [5.0, 6.0, 7.0, 8.0, 9.0]
            )

    def test_save_with_negative_coefficients(self):
        """Test that MetalogBase.save handles negative coefficient values correctly."""
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_metalog.json"

            params = MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.OLS,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=4,
            )
            results = Metalog(
                metalog_params=params,
                a=jnp.array([-10.5, -5.3, 0.0, 7.8]),
            )
            results.save(save_path)

            with open(save_path) as f:
                loaded_data = json.load(f)

            np.testing.assert_array_almost_equal(
                loaded_data["a"], [-10.5, -5.3, 0.0, 7.8]
            )

    def test_save_with_large_coefficient_array(self):
        """Test that MetalogBase.save handles larger coefficient arrays correctly."""
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_metalog.json"

            # Create a distribution with many terms
            num_terms = 20
            coefficients = np.random.randn(num_terms)

            params = MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.OLS,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=num_terms,
            )
            results = Metalog(
                metalog_params=params,
                a=jnp.array(coefficients),
            )
            results.save(save_path)

            with open(save_path) as f:
                loaded_data = json.load(f)

            self.assertEqual(len(loaded_data["a"]), num_terms)
            np.testing.assert_array_almost_equal(loaded_data["a"], coefficients)


class MetalogBaseLoadTest(parameterized.TestCase):
    """Test suite for the MetalogBase.load method.

    Tests the load functionality defined in metalog_jax.base.MetalogBase to ensure
    metalog distributions can be properly deserialized from JSON files created by
    the save method.
    """

    @parameterized.named_parameters(
        {
            "testcase_name": "unbounded_3_terms",
            "boundedness": MetalogBoundedness.UNBOUNDED,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
            "num_terms": 3,
            "coefficients": [1.0, 2.0, 3.0],
        },
        {
            "testcase_name": "strictly_lower_5_terms",
            "boundedness": MetalogBoundedness.STRICTLY_LOWER_BOUND,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 5.0,
            "upper_bound": 0.0,
            "num_terms": 5,
            "coefficients": [0.5, 2.5, 1.5, 3.5, 4.5],
        },
        {
            "testcase_name": "strictly_upper_4_terms",
            "boundedness": MetalogBoundedness.STRICTLY_UPPER_BOUND,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "num_terms": 4,
            "coefficients": [10.0, 20.0, 30.0, 40.0],
        },
        {
            "testcase_name": "bounded_7_terms",
            "boundedness": MetalogBoundedness.BOUNDED,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": -10.0,
            "upper_bound": 10.0,
            "num_terms": 7,
            "coefficients": [-3.0, 2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        },
    )
    def test_load_reconstructs_metalog_distribution(
        self, boundedness, method, lower_bound, upper_bound, num_terms, coefficients
    ):
        """Test that MetalogBase.load correctly reconstructs a Metalog instance from JSON.

        Args:
            boundedness: Type of boundedness for the distribution.
            method: Fitting method used.
            lower_bound: Lower bound value.
            upper_bound: Upper bound value.
            num_terms: Number of metalog terms.
            coefficients: Coefficient vector for the distribution.
        """
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create and save original Metalog
            original_params = MetalogParameters(
                boundedness=boundedness,
                method=method,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                num_terms=num_terms,
            )
            original_results = Metalog(
                metalog_params=original_params,
                a=jnp.array(coefficients),
            )
            save_path = Path(tmpdir) / "test_metalog.json"
            original_results.save(save_path)

            # Load the Metalog
            loaded_results = Metalog.load(save_path)

            # Verify all attributes match
            self.assertEqual(loaded_results.boundedness, boundedness)
            self.assertEqual(loaded_results.metalog_params.method, method)
            self.assertEqual(loaded_results.lower_bound, lower_bound)
            self.assertEqual(loaded_results.upper_bound, upper_bound)
            self.assertEqual(loaded_results.num_terms, num_terms)
            np.testing.assert_array_almost_equal(loaded_results.a, coefficients)

    def test_load_enum_deserialization(self):
        """Test that MetalogBase.load correctly deserializes IntEnum values."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_metalog.json"

            # Create and save with specific enum values
            params = MetalogParameters(
                boundedness=MetalogBoundedness.BOUNDED,
                method=MetalogFitMethod.Lasso,
                lower_bound=-5.0,
                upper_bound=5.0,
                num_terms=3,
            )
            results = Metalog(
                metalog_params=params,
                a=jnp.array([1.0, 2.0, 3.0]),
            )
            results.save(save_path)

            # Load and verify enum types
            loaded_results = Metalog.load(save_path)

            # Check that loaded values are proper IntEnum instances
            self.assertIsInstance(loaded_results.boundedness, MetalogBoundedness)
            self.assertIsInstance(
                loaded_results.metalog_params.method, MetalogFitMethod
            )
            self.assertEqual(loaded_results.boundedness, MetalogBoundedness.BOUNDED)
            self.assertEqual(
                loaded_results.metalog_params.method, MetalogFitMethod.Lasso
            )

    def test_load_jax_array_reconstruction(self):
        """Test that MetalogBase.load correctly converts list back to JAX array."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_metalog.json"

            # Create and save with specific coefficients
            coefficients = jnp.array([1.5, 2.5, 3.5, 4.5])
            params = MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.OLS,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=4,
            )
            results = Metalog(metalog_params=params, a=coefficients)
            results.save(save_path)

            # Load and verify array type and values
            loaded_results = Metalog.load(save_path)

            # Verify it's a JAX array
            self.assertIsInstance(loaded_results.a, jnp.ndarray)
            # Verify values match
            np.testing.assert_array_almost_equal(loaded_results.a, coefficients)
            # Verify shape matches
            self.assertEqual(loaded_results.a.shape, coefficients.shape)

    def test_load_with_negative_coefficients(self):
        """Test that MetalogBase.load handles negative coefficient values correctly."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_metalog.json"

            coefficients = jnp.array([-10.5, 5.3, 0.0, -7.8])
            params = MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.OLS,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=4,
            )
            results = Metalog(metalog_params=params, a=coefficients)
            results.save(save_path)

            loaded_results = Metalog.load(save_path)

            np.testing.assert_array_almost_equal(loaded_results.a, coefficients)

    def test_load_with_large_coefficient_array(self):
        """Test that MetalogBase.load handles larger coefficient arrays correctly."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "test_metalog.json"

            num_terms = 20
            # A logistic's a2 = 1 with small random higher terms, which the
            # certificate accepts: a load refuses coefficients it rejects
            rng = np.random.default_rng(0)
            coefficients = np.concatenate(
                [[0.0, 1.0], 0.1 * rng.standard_normal(num_terms - 2)]
            )

            params = MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.OLS,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=num_terms,
            )
            results = Metalog(metalog_params=params, a=jnp.array(coefficients))
            results.save(save_path)

            loaded_results = Metalog.load(save_path)

            self.assertEqual(len(loaded_results.a), num_terms)
            np.testing.assert_array_almost_equal(loaded_results.a, coefficients)

    def test_load_nonexistent_file(self):
        """Test that MetalogBase.load raises FileNotFoundError for nonexistent files."""
        from pathlib import Path

        nonexistent_path = Path("/tmp/nonexistent_metalog_file_12345.json")

        with self.assertRaises(FileNotFoundError):
            Metalog.load(nonexistent_path)

    def test_load_invalid_json(self):
        """Test that MetalogBase.load raises JSONDecodeError for invalid JSON files."""
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "invalid.json"

            # Write invalid JSON to file
            with open(save_path, "w") as f:
                f.write("{invalid json content")

            with self.assertRaises(json.JSONDecodeError):
                Metalog.load(save_path)

    def test_load_missing_required_fields(self):
        """Test that MetalogBase.load raises KeyError when JSON is missing required fields."""
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "incomplete.json"

            # Write JSON missing required fields
            incomplete_data = {
                "a": [1.0, 2.0, 3.0],
                # Missing "metalog_params" field
            }
            with open(save_path, "w") as f:
                json.dump(incomplete_data, f)

            with self.assertRaises(KeyError):
                Metalog.load(save_path)

    def test_load_invalid_enum_value(self):
        """Test that MetalogBase.load raises ValueError for invalid enum values."""
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "invalid_enum.json"

            # Write JSON with invalid enum value
            invalid_data = {
                "a": [1.0, 2.0, 3.0],
                "metalog_params": {
                    "boundedness": 999,  # Invalid enum value
                    "method": 1,
                    "lower_bound": 0.0,
                    "upper_bound": 0.0,
                    "num_terms": 3,
                },
            }
            with open(save_path, "w") as f:
                json.dump(invalid_data, f)

            with self.assertRaises(ValueError):
                Metalog.load(save_path)

    def test_save_load_roundtrip(self):
        """Test that save followed by load preserves all data (roundtrip test)."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "roundtrip.json"

            # Create original Metalog with varied data
            original_params = MetalogParameters(
                boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
                method=MetalogFitMethod.Lasso,
                lower_bound=10.0,
                upper_bound=0.0,
                num_terms=6,
            )
            original_coefficients = jnp.array([1.1, 2.2, 3.3, 4.4, 5.5, 6.6])
            original_results = Metalog(
                metalog_params=original_params,
                a=original_coefficients,
            )

            # Save and load
            original_results.save(save_path)
            loaded_results = Metalog.load(save_path)

            # Verify complete equality using __eq__ method
            self.assertEqual(loaded_results, original_results)

            # Verify types are correct
            self.assertIsInstance(loaded_results.boundedness, MetalogBoundedness)
            self.assertIsInstance(
                loaded_results.metalog_params.method, MetalogFitMethod
            )
            self.assertIsInstance(loaded_results.a, jnp.ndarray)


class MetalogBaseDumpsTest(parameterized.TestCase):
    """Test suite for the MetalogBase.dumps method.

    Tests the dumps functionality defined in metalog_jax.base.MetalogBase to ensure
    metalog distributions can be properly serialized to JSON strings.
    """

    @parameterized.named_parameters(
        {
            "testcase_name": "unbounded_3_terms",
            "boundedness": MetalogBoundedness.UNBOUNDED,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
            "num_terms": 3,
            "coefficients": [1.0, 2.0, 3.0],
        },
        {
            "testcase_name": "strictly_lower_5_terms",
            "boundedness": MetalogBoundedness.STRICTLY_LOWER_BOUND,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 5.0,
            "upper_bound": 0.0,
            "num_terms": 5,
            "coefficients": [0.5, 1.5, 2.5, 3.5, 4.5],
        },
        {
            "testcase_name": "strictly_upper_4_terms",
            "boundedness": MetalogBoundedness.STRICTLY_UPPER_BOUND,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "num_terms": 4,
            "coefficients": [10.0, 20.0, 30.0, 40.0],
        },
        {
            "testcase_name": "bounded_7_terms",
            "boundedness": MetalogBoundedness.BOUNDED,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": -10.0,
            "upper_bound": 10.0,
            "num_terms": 7,
            "coefficients": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        },
    )
    def test_dumps_returns_valid_json_string(
        self, boundedness, method, lower_bound, upper_bound, num_terms, coefficients
    ):
        """Test that MetalogBase.dumps returns a valid JSON string with correct content.

        Args:
            boundedness: Type of boundedness for the distribution.
            method: Fitting method used.
            lower_bound: Lower bound value.
            upper_bound: Upper bound value.
            num_terms: Number of metalog terms.
            coefficients: Coefficient vector for the distribution.
        """
        import json

        # Create MetalogParameters
        params = MetalogParameters(
            boundedness=boundedness,
            method=method,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            num_terms=num_terms,
        )

        # Create Metalog with test coefficients
        results = Metalog(
            metalog_params=params,
            a=jnp.array(coefficients),
        )

        # Get JSON string
        json_str = results.dumps()

        # Verify it's a valid JSON string
        self.assertIsInstance(json_str, str)
        loaded_data = json.loads(json_str)

        # Check that JSON has expected structure
        self.assertIn("a", loaded_data)
        self.assertIn("metalog_params", loaded_data)

        # Verify parameters are serialized correctly
        self.assertEqual(loaded_data["metalog_params"]["boundedness"], boundedness)
        self.assertEqual(loaded_data["metalog_params"]["method"], method)
        self.assertEqual(loaded_data["metalog_params"]["lower_bound"], lower_bound)
        self.assertEqual(loaded_data["metalog_params"]["upper_bound"], upper_bound)
        self.assertEqual(loaded_data["metalog_params"]["num_terms"], num_terms)

        # Verify coefficients are serialized correctly
        np.testing.assert_array_almost_equal(loaded_data["a"], coefficients)

    def test_dumps_with_negative_coefficients(self):
        """Test that MetalogBase.dumps handles negative coefficient values correctly."""
        import json

        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=4,
        )
        results = Metalog(
            metalog_params=params,
            a=jnp.array([-10.5, -5.3, 0.0, 7.8]),
        )

        json_str = results.dumps()
        loaded_data = json.loads(json_str)

        np.testing.assert_array_almost_equal(loaded_data["a"], [-10.5, -5.3, 0.0, 7.8])

    def test_dumps_with_large_coefficient_array(self):
        """Test that MetalogBase.dumps handles larger coefficient arrays correctly."""
        import json

        num_terms = 20
        coefficients = np.random.randn(num_terms)

        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=num_terms,
        )
        results = Metalog(
            metalog_params=params,
            a=jnp.array(coefficients),
        )

        json_str = results.dumps()
        loaded_data = json.loads(json_str)

        self.assertEqual(len(loaded_data["a"]), num_terms)
        np.testing.assert_array_almost_equal(loaded_data["a"], coefficients)


class MetalogBaseLoadsTest(parameterized.TestCase):
    """Test suite for the MetalogBase.loads method.

    Tests the loads functionality defined in metalog_jax.base.MetalogBase to ensure
    metalog distributions can be properly deserialized from JSON strings created by
    the dumps method.
    """

    @parameterized.named_parameters(
        {
            "testcase_name": "unbounded_3_terms",
            "boundedness": MetalogBoundedness.UNBOUNDED,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 0.0,
            "upper_bound": 0.0,
            "num_terms": 3,
            "coefficients": [1.0, 2.0, 3.0],
        },
        {
            "testcase_name": "strictly_lower_5_terms",
            "boundedness": MetalogBoundedness.STRICTLY_LOWER_BOUND,
            "method": MetalogFitMethod.OLS,
            "lower_bound": 5.0,
            "upper_bound": 0.0,
            "num_terms": 5,
            "coefficients": [0.5, 2.5, 1.5, 3.5, 4.5],
        },
        {
            "testcase_name": "strictly_upper_4_terms",
            "boundedness": MetalogBoundedness.STRICTLY_UPPER_BOUND,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "num_terms": 4,
            "coefficients": [10.0, 20.0, 30.0, 40.0],
        },
        {
            "testcase_name": "bounded_7_terms",
            "boundedness": MetalogBoundedness.BOUNDED,
            "method": MetalogFitMethod.Lasso,
            "lower_bound": -10.0,
            "upper_bound": 10.0,
            "num_terms": 7,
            "coefficients": [-3.0, 2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        },
    )
    def test_loads_reconstructs_metalog_distribution(
        self, boundedness, method, lower_bound, upper_bound, num_terms, coefficients
    ):
        """Test that MetalogBase.loads correctly reconstructs a Metalog instance from JSON string.

        Args:
            boundedness: Type of boundedness for the distribution.
            method: Fitting method used.
            lower_bound: Lower bound value.
            upper_bound: Upper bound value.
            num_terms: Number of metalog terms.
            coefficients: Coefficient vector for the distribution.
        """
        # Create and serialize original Metalog
        original_params = MetalogParameters(
            boundedness=boundedness,
            method=method,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            num_terms=num_terms,
        )
        original_results = Metalog(
            metalog_params=original_params,
            a=jnp.array(coefficients),
        )
        json_str = original_results.dumps()

        # Load the Metalog from JSON string
        loaded_results = Metalog.loads(json_str)

        # Verify all attributes match
        self.assertEqual(loaded_results.boundedness, boundedness)
        self.assertEqual(loaded_results.metalog_params.method, method)
        self.assertEqual(loaded_results.lower_bound, lower_bound)
        self.assertEqual(loaded_results.upper_bound, upper_bound)
        self.assertEqual(loaded_results.num_terms, num_terms)
        np.testing.assert_array_almost_equal(loaded_results.a, coefficients)

    def test_loads_enum_deserialization(self):
        """Test that MetalogBase.loads correctly deserializes IntEnum values."""
        # Create and serialize with specific enum values
        params = MetalogParameters(
            boundedness=MetalogBoundedness.BOUNDED,
            method=MetalogFitMethod.Lasso,
            lower_bound=-5.0,
            upper_bound=5.0,
            num_terms=3,
        )
        results = Metalog(
            metalog_params=params,
            a=jnp.array([1.0, 2.0, 3.0]),
        )
        json_str = results.dumps()

        # Load and verify enum types
        loaded_results = Metalog.loads(json_str)

        # Check that loaded values are proper IntEnum instances
        self.assertIsInstance(loaded_results.boundedness, MetalogBoundedness)
        self.assertIsInstance(loaded_results.metalog_params.method, MetalogFitMethod)
        self.assertEqual(loaded_results.boundedness, MetalogBoundedness.BOUNDED)
        self.assertEqual(loaded_results.metalog_params.method, MetalogFitMethod.Lasso)

    def test_loads_jax_array_reconstruction(self):
        """Test that MetalogBase.loads correctly converts list back to JAX array."""
        # Create and serialize with specific coefficients
        coefficients = jnp.array([1.5, 2.5, 3.5, 4.5])
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=4,
        )
        results = Metalog(metalog_params=params, a=coefficients)
        json_str = results.dumps()

        # Load and verify array type and values
        loaded_results = Metalog.loads(json_str)

        # Verify it's a JAX array
        self.assertIsInstance(loaded_results.a, jnp.ndarray)
        # Verify values match
        np.testing.assert_array_almost_equal(loaded_results.a, coefficients)
        # Verify shape matches
        self.assertEqual(loaded_results.a.shape, coefficients.shape)

    def test_loads_with_negative_coefficients(self):
        """Test that MetalogBase.loads handles negative coefficient values correctly."""
        coefficients = jnp.array([-10.5, 5.3, 0.0, -7.8])
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=4,
        )
        results = Metalog(metalog_params=params, a=coefficients)
        json_str = results.dumps()

        loaded_results = Metalog.loads(json_str)

        np.testing.assert_array_almost_equal(loaded_results.a, coefficients)

    def test_loads_with_large_coefficient_array(self):
        """Test that MetalogBase.loads handles larger coefficient arrays correctly."""
        num_terms = 20
        # A logistic's a2 = 1 with small random higher terms, which the
        # certificate accepts: a load refuses coefficients it rejects
        rng = np.random.default_rng(0)
        coefficients = np.concatenate(
            [[0.0, 1.0], 0.1 * rng.standard_normal(num_terms - 2)]
        )

        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=num_terms,
        )
        results = Metalog(metalog_params=params, a=jnp.array(coefficients))
        json_str = results.dumps()

        loaded_results = Metalog.loads(json_str)

        self.assertEqual(len(loaded_results.a), num_terms)
        np.testing.assert_array_almost_equal(loaded_results.a, coefficients)

    def test_loads_invalid_json(self):
        """Test that MetalogBase.loads raises JSONDecodeError for invalid JSON strings."""
        import json

        invalid_json = "{invalid json content"

        with self.assertRaises(json.JSONDecodeError):
            Metalog.loads(invalid_json)

    def test_loads_missing_required_fields(self):
        """Test that MetalogBase.loads raises KeyError when JSON is missing required fields."""
        import json

        # JSON missing required fields
        incomplete_data = {
            "a": [1.0, 2.0, 3.0],
            # Missing "metalog_params" field
        }
        json_str = json.dumps(incomplete_data)

        with self.assertRaises(KeyError):
            Metalog.loads(json_str)

    def test_loads_invalid_enum_value(self):
        """Test that MetalogBase.loads raises ValueError for invalid enum values."""
        import json

        # JSON with invalid enum value
        invalid_data = {
            "a": [1.0, 2.0, 3.0],
            "metalog_params": {
                "boundedness": 999,  # Invalid enum value
                "method": 1,
                "lower_bound": 0.0,
                "upper_bound": 0.0,
                "num_terms": 3,
            },
        }
        json_str = json.dumps(invalid_data)

        with self.assertRaises(ValueError):
            Metalog.loads(json_str)

    def test_dumps_loads_roundtrip(self):
        """Test that dumps followed by loads preserves all data (roundtrip test)."""
        # Create original Metalog with varied data
        original_params = MetalogParameters(
            boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
            method=MetalogFitMethod.Lasso,
            lower_bound=10.0,
            upper_bound=0.0,
            num_terms=6,
        )
        original_coefficients = jnp.array([1.1, 2.2, 3.3, 4.4, 5.5, 6.6])
        original_results = Metalog(
            metalog_params=original_params,
            a=original_coefficients,
        )

        # Dumps and loads roundtrip
        json_str = original_results.dumps()
        loaded_results = Metalog.loads(json_str)

        # Verify complete equality using __eq__ method
        self.assertEqual(loaded_results, original_results)

        # Verify types are correct
        self.assertIsInstance(loaded_results.boundedness, MetalogBoundedness)
        self.assertIsInstance(loaded_results.metalog_params.method, MetalogFitMethod)
        self.assertIsInstance(loaded_results.a, jnp.ndarray)


class SPTMetalogSerializationTest(parameterized.TestCase):
    """Regression tests: SPT metalogs save and load."""

    COEFFICIENTS = (0.5, 1.0, 0.25)
    # (name, boundedness, lower bound, upper bound, the JSON dumps() writes)
    CASES = (
        (
            "unbounded",
            MetalogBoundedness.UNBOUNDED,
            0.0,
            0.0,
            '{"a": [0.5, 1.0, 0.25], "metalog_params": {"boundedness": 1, '
            '"lower_bound": 0.0, "upper_bound": 0.0, "alpha": 0.1}}',
        ),
        (
            "strictly_lower_bound",
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            -2.0,
            0.0,
            '{"a": [0.5, 1.0, 0.25], "metalog_params": {"boundedness": 2, '
            '"lower_bound": -2.0, "upper_bound": 0.0, "alpha": 0.1}}',
        ),
        (
            "strictly_upper_bound",
            MetalogBoundedness.STRICTLY_UPPER_BOUND,
            0.0,
            15.0,
            '{"a": [0.5, 1.0, 0.25], "metalog_params": {"boundedness": 3, '
            '"lower_bound": 0.0, "upper_bound": 15.0, "alpha": 0.1}}',
        ),
        (
            "bounded",
            MetalogBoundedness.BOUNDED,
            -2.0,
            15.0,
            '{"a": [0.5, 1.0, 0.25], "metalog_params": {"boundedness": 4, '
            '"lower_bound": -2.0, "upper_bound": 15.0, "alpha": 0.1}}',
        ),
    )
    # The JSON Metalog.dumps writes, which SPT serialization leaves unchanged
    METALOG_JSON = (
        '{"a": [0.5, 1.0, 0.25], "metalog_params": {"boundedness": 1, '
        '"method": 1, "lower_bound": 0.0, "upper_bound": 0.0, "num_terms": 3}}'
    )

    def _spt(self, boundedness, lower, upper):
        """Return an SPTMetalog with the class coefficients and alpha = 0.1."""
        params = SPTMetalogParameters(
            boundedness=boundedness, alpha=0.1, lower_bound=lower, upper_bound=upper
        )
        return SPTMetalog(metalog_params=params, a=jnp.asarray(self.COEFFICIENTS))

    def _assert_same_model(self, loaded, spt):
        """Check the loaded model is an equal SPTMetalog with the same ppf."""
        self.assertIsInstance(loaded, SPTMetalog)
        self.assertIsInstance(loaded.metalog_params, SPTMetalogParameters)
        self.assertEqual(loaded, spt)
        self.assertIs(loaded.boundedness, spt.boundedness)
        y = jnp.array([0.1, 0.5, 0.9])
        np.testing.assert_array_equal(loaded.ppf(y), spt.ppf(y))

    @parameterized.named_parameters(*CASES)
    def test_dumps_writes_alpha_and_no_fit_method(
        self, boundedness, lower, upper, saved
    ):
        """dumps() writes the coefficients, boundedness, bounds and alpha."""
        self.assertEqual(self._spt(boundedness, lower, upper).dumps(), saved)

    @parameterized.named_parameters(*CASES)
    def test_dumps_loads_round_trip(self, boundedness, lower, upper, saved):
        """SPTMetalog.loads(dumps()) returns an equal SPTMetalog."""
        spt = self._spt(boundedness, lower, upper)
        self._assert_same_model(SPTMetalog.loads(spt.dumps()), spt)
        self._assert_same_model(SPTMetalog.loads(saved), spt)

    @parameterized.named_parameters(*CASES)
    def test_save_load_round_trip(self, boundedness, lower, upper, saved):
        """SPTMetalog.load after save() returns an equal SPTMetalog."""
        import tempfile
        from pathlib import Path

        spt = self._spt(boundedness, lower, upper)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "spt.json"
            spt.save(path)
            self.assertEqual(path.read_text(), saved)
            self._assert_same_model(SPTMetalog.load(path), spt)

    def test_fitted_spt_metalog_round_trip(self):
        """A model from fit_spt_metalog survives dumps() and loads()."""
        params = SPTMetalogParameters(
            boundedness=MetalogBoundedness.STRICTLY_UPPER_BOUND,
            alpha=0.1,
            lower_bound=0.0,
            upper_bound=12.0,
        )
        spt = fit_spt_metalog(
            jnp.array([2.08, 4.1, 8.06]), params, precomputed_quantiles=True
        )
        self._assert_same_model(SPTMetalog.loads(spt.dumps()), spt)

    def test_loading_the_other_kind_of_json_raises(self):
        """Each class rejects the other's JSON and names the right loader."""
        spt_json = self.CASES[0][-1]
        with self.assertRaisesRegex(ValueError, "SPTMetalog.loads"):
            Metalog.loads(spt_json)
        with self.assertRaisesRegex(ValueError, "Metalog.loads"):
            SPTMetalog.loads(self.METALOG_JSON)

    def test_metalog_json_is_unchanged(self):
        """Metalog JSON keeps its fit method and number of terms."""
        loaded = Metalog.loads(self.METALOG_JSON)
        self.assertIs(loaded.method, MetalogFitMethod.OLS)
        self.assertEqual(loaded.dumps(), self.METALOG_JSON)

    def test_spt_metalog_has_no_fit_method(self):
        """Reading method raises AttributeError: an SPT fit has no regression."""
        spt = self._spt(MetalogBoundedness.UNBOUNDED, 0.0, 0.0)
        with self.assertRaisesRegex(AttributeError, "no fit method"):
            _ = spt.method
        self.assertFalse(hasattr(spt, "method"))


class MetalogCoefficientCoercionTest(parameterized.TestCase):
    """Regression tests: list or tuple ``a`` must behave like an array."""

    # The coefficients below were fitted in the 2016 term order
    BOUNDED_PARAMS = MetalogParameters(
        boundedness=MetalogBoundedness.BOUNDED,
        method=MetalogFitMethod.OLS,
        lower_bound=0.0,
        upper_bound=100.0,
        num_terms=9,
        term_order=TermOrder.KEELIN_2016,
    )
    BOUNDED_COEFFICIENTS: ClassVar[list[float]] = [
        0.05007640896849727,
        -0.002588965892559015,
        0.029259325649691956,
        0.04859112402900226,
        -0.11992935334985189,
        0.031077557519399026,
        0.0318654614286282,
        -0.11876134898672946,
        0.611456711514515,
    ]

    def setUp(self):
        """Build the array-backed reference distribution."""
        super().setUp()
        self.reference = Metalog(
            metalog_params=self.BOUNDED_PARAMS, a=jnp.array(self.BOUNDED_COEFFICIENTS)
        )
        self.y = jnp.array([0.1, 0.5, 0.9])

    @parameterized.named_parameters(
        ("list", list),
        ("tuple", tuple),
    )
    def test_sequence_coerced_to_float64_jax_array(self, container):
        """Test that a list or tuple is stored as a float64 jax.Array."""
        m = Metalog(
            metalog_params=self.BOUNDED_PARAMS, a=container(self.BOUNDED_COEFFICIENTS)
        )

        self.assertIsInstance(m.a, jax.Array)
        self.assertEqual(m.a.dtype, jnp.float64)
        self.assertEqual(m.a.shape, (9,))
        np.testing.assert_array_equal(m.a, self.reference.a)

    @parameterized.named_parameters(
        ("numpy_array", np.array),
        ("jax_array", jnp.array),
    )
    def test_array_passed_through_unchanged(self, array_fn):
        """Test that array coefficients are stored as given, not copied."""
        a = array_fn(self.BOUNDED_COEFFICIENTS)
        m = Metalog(metalog_params=self.BOUNDED_PARAMS, a=a)

        self.assertIs(m.a, a)

    def test_integer_list_coerced_to_float(self):
        """Test that integer coefficients become float64."""
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=3,
        )
        m = Metalog(metalog_params=params, a=[0, 1, 0])

        self.assertEqual(m.a.dtype, jnp.float64)
        np.testing.assert_allclose(m.ppf(self.y), jnp.log(self.y / (1 - self.y)))

    @parameterized.named_parameters(
        ("list", list),
        ("tuple", tuple),
    )
    def test_sequence_matches_array(self, container):
        """Test that every distribution method matches the array-backed reference."""
        m = Metalog(
            metalog_params=self.BOUNDED_PARAMS, a=container(self.BOUNDED_COEFFICIENTS)
        )
        rv_params = MetalogRandomVariableParameters(
            prng_params=JaxUniformDistributionParameters(seed=1),
            size=10_000,
        )

        np.testing.assert_array_equal(m.rvs(rv_params), self.reference.rvs(rv_params))
        np.testing.assert_array_equal(m.pdf(self.y), self.reference.pdf(self.y))
        np.testing.assert_array_equal(m.ppf(self.y), self.reference.ppf(self.y))
        np.testing.assert_array_equal(m.q(self.y), self.reference.q(self.y))
        self.assertEqual(m.cdf(51.0), self.reference.cdf(51.0))
        self.assertEqual(m.mean, self.reference.mean)
        self.assertEqual(m.median, self.reference.median)
        self.assertEqual(m.std, self.reference.std)
        self.assertEqual(m.mode, self.reference.mode)

    @parameterized.named_parameters(
        ("list", list),
        ("tuple", tuple),
    )
    def test_sequence_equality_and_serialization(self, container):
        """Test __eq__ and a dumps/loads round trip."""
        m = Metalog(
            metalog_params=self.BOUNDED_PARAMS, a=container(self.BOUNDED_COEFFICIENTS)
        )

        self.assertEqual(m, self.reference)
        self.assertEqual(Metalog.loads(m.dumps()), m)

    def test_spt_metalog_list_coerced(self):
        """Test that SPTMetalog inherits the coercion."""
        params = SPTMetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
            alpha=0.1,
        )
        coefficients = [10.0, 2.0, 0.5]
        m = SPTMetalog(metalog_params=params, a=coefficients)
        reference = SPTMetalog(metalog_params=params, a=jnp.array(coefficients))

        self.assertIsInstance(m.a, jax.Array)
        np.testing.assert_array_equal(m.ppf(self.y), reference.ppf(self.y))

    def test_pytree_transforms_still_work(self):
        """Test jit, vmap, eval_shape and tree.map on a list-built distribution."""
        m = Metalog(metalog_params=self.BOUNDED_PARAMS, a=self.BOUNDED_COEFFICIENTS)

        total = jax.jit(lambda mm: mm.a.sum())(m)
        np.testing.assert_allclose(total, sum(self.BOUNDED_COEFFICIENTS))

        shape = jax.eval_shape(lambda mm: mm.a * 2, m)
        self.assertEqual(shape.shape, (9,))
        self.assertEqual(shape.dtype, jnp.float64)

        self.assertIsNone(jax.tree.map(lambda _: None, m).a)

        batched = jax.tree.map(lambda *xs: jnp.stack(xs), m, self.reference)
        ppf = jax.vmap(lambda mm: mm._ppf(self.y, 9))(batched)
        expected = self.reference._ppf(self.y, 9)
        np.testing.assert_allclose(ppf, jnp.stack([expected, expected]))


class MetalogQuantileAliasTest(parameterized.TestCase):
    """Regression tests: q() must match ppf() for every boundedness."""

    LOWER_BOUND = 2.0
    UPPER_BOUND = 10.0

    def _params(self, boundedness, num_terms):
        """Build OLS parameters on [LOWER_BOUND, UPPER_BOUND]."""
        return MetalogParameters(
            boundedness=boundedness,
            method=MetalogFitMethod.OLS,
            lower_bound=self.LOWER_BOUND,
            upper_bound=self.UPPER_BOUND,
            num_terms=num_terms,
        )

    @parameterized.named_parameters(
        (
            "unbounded",
            MetalogBoundedness.UNBOUNDED,
            lambda y, lo, hi: jnp.log(y / (1 - y)),
        ),
        (
            "strictly_lower_bound",
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            lambda y, lo, hi: lo + y / (1 - y),
        ),
        (
            "strictly_upper_bound",
            MetalogBoundedness.STRICTLY_UPPER_BOUND,
            lambda y, lo, hi: hi - (1 - y) / y,
        ),
        (
            "bounded",
            MetalogBoundedness.BOUNDED,
            lambda y, lo, hi: lo + (hi - lo) * y,
        ),
    )
    def test_q_matches_closed_form(self, boundedness, expected_fn):
        """Test q() against exact quantiles of a = [0, 1, 0], where M(y) = logit(y)."""
        m = Metalog(
            metalog_params=self._params(boundedness, num_terms=3),
            a=jnp.array([0.0, 1.0, 0.0]),
        )
        y = jnp.array([0.1, 0.25, 0.5, 0.75, 0.9])

        np.testing.assert_allclose(
            m.q(y), expected_fn(y, self.LOWER_BOUND, self.UPPER_BOUND)
        )

    @parameterized.named_parameters(
        ("unbounded", MetalogBoundedness.UNBOUNDED),
        ("strictly_lower_bound", MetalogBoundedness.STRICTLY_LOWER_BOUND),
        ("strictly_upper_bound", MetalogBoundedness.STRICTLY_UPPER_BOUND),
        ("bounded", MetalogBoundedness.BOUNDED),
    )
    def test_q_matches_ppf_for_fitted_metalog(self, boundedness):
        """Test that q() matches ppf() and stays inside the data's range for a fit."""
        rng = np.random.default_rng(0)
        x = self.LOWER_BOUND + (self.UPPER_BOUND - self.LOWER_BOUND) * rng.beta(
            2.0, 5.0, size=1_000
        )
        data = MetalogInputData.from_values(
            x=jnp.asarray(x), y=DEFAULT_Y, precomputed_quantiles=False
        )
        m = fit(data, self._params(boundedness, num_terms=5))
        y = jnp.array([0.01, 0.1, 0.5, 0.9, 0.99])
        q = m.q(y)

        np.testing.assert_allclose(q, m.ppf(y))
        self.assertTrue(jnp.all((q > self.LOWER_BOUND) & (q < self.UPPER_BOUND)))


class QuantileTransformTest(parameterized.TestCase):
    """Tests for MetalogBase.quantile_transform and inverse_quantile_transform."""

    LOWER_BOUND = 2.0
    UPPER_BOUND = 10.0
    # Inside (LOWER_BOUND, UPPER_BOUND), so valid for every boundedness type
    X = (2.5, 4.0, 6.0, 9.5)

    @parameterized.named_parameters(
        ("unbounded", MetalogBoundedness.UNBOUNDED, lambda x, lo, hi: x),
        (
            "strictly_lower_bound",
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            lambda x, lo, hi: np.log(x - lo),
        ),
        (
            "strictly_upper_bound",
            MetalogBoundedness.STRICTLY_UPPER_BOUND,
            lambda x, lo, hi: -np.log(hi - x),
        ),
        (
            "bounded",
            MetalogBoundedness.BOUNDED,
            lambda x, lo, hi: np.log((x - lo) / (hi - x)),
        ),
    )
    def test_transform_matches_closed_form_and_inverts(self, boundedness, expected):
        """The transform matches its closed form, and the inverse undoes it."""
        x = jnp.asarray(self.X)
        lo, hi = self.LOWER_BOUND, self.UPPER_BOUND
        z = Metalog.quantile_transform(x, boundedness, lo, hi)
        # Same operations as the closed form, so only float64 rounding remains
        np.testing.assert_allclose(z, expected(np.asarray(self.X), lo, hi), rtol=1e-12)
        back = Metalog.inverse_quantile_transform(z, boundedness, lo, hi)
        np.testing.assert_allclose(back, self.X, rtol=1e-12)


class MetalogPpfPrecisionTest(absltest.TestCase):
    """Tests that ppf evaluates its basis in the coefficients' precision."""

    def test_float32_probabilities_match_float64(self):
        """Float32 probabilities give the same ppf as the same values in float64."""
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=3,
        )
        m = Metalog(params, jnp.array([5.0, 1.5, 0.4]))
        y32 = jnp.array([0.01, 0.1, 0.5, 0.9, 0.99], dtype=jnp.float32)
        np.testing.assert_array_equal(m.ppf(y32), m.ppf(y32.astype(jnp.float64)))


class MetalogRvsHdrTrialTest(absltest.TestCase):
    """Tests that rvs starts its HDR trials at HDRPRNGParameters.trial."""

    def _draws(self, size, trial):
        """Return rvs draws from an unbounded 3-term metalog."""
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=3,
        )
        m = Metalog(params, jnp.array([5.0, 1.5, 0.4]))
        rv_params = MetalogRandomVariableParameters(
            prng_params=HDRPRNGParameters(trial=trial), size=size
        )
        return m.rvs(rv_params)

    def test_trial_changes_the_draws(self):
        """Different trial values give different draws."""
        self.assertFalse(jnp.array_equal(self._draws(5, 1), self._draws(5, 2)))

    def test_later_trial_continues_the_stream(self):
        """Starting at trial 6 gives draws 6 to 10 of a batch starting at trial 1."""
        np.testing.assert_array_equal(self._draws(10, 1)[5:], self._draws(5, 6))


class MetalogInputDataTest(parameterized.TestCase):
    """Test suite for the MetalogInputData dataclass.

    Tests the creation, validation, and behavior of MetalogInputData instances,
    including comprehensive validation of well-formed and invalid inputs.
    """

    # Test valid instance creation with precomputed quantiles
    @parameterized.named_parameters(
        {
            "testcase_name": "minimal_valid_precomputed",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "many_terms_precomputed",
            "x": jnp.array([0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0]),
            "y": jnp.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]),
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "negative_quantiles_precomputed",
            "x": jnp.array([-10.0, -5.0, 0.0, 5.0, 10.0]),
            "y": jnp.array([0.1, 0.3, 0.5, 0.7, 0.9]),
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "small_range_precomputed",
            "x": jnp.array([0.001, 0.002, 0.003]),
            "y": jnp.array([0.25, 0.5, 0.75]),
            "precomputed_quantiles": True,
        },
    )
    def test_from_values_valid_precomputed_quantiles(self, x, y, precomputed_quantiles):
        """Test that from_values creates valid instances with precomputed quantiles.

        Args:
            x: Array of quantile values.
            y: Array of probability levels.
            precomputed_quantiles: Flag indicating precomputed quantiles.
        """
        data = MetalogInputData.from_values(
            x=x, y=y, precomputed_quantiles=precomputed_quantiles
        )

        # Verify all fields are set correctly
        np.testing.assert_array_almost_equal(data.x, x)
        np.testing.assert_array_almost_equal(data.y, y)
        self.assertEqual(data.precomputed_quantiles, precomputed_quantiles)

    # Test valid instance creation with raw sample data
    @parameterized.named_parameters(
        {
            "testcase_name": "minimal_valid_samples",
            "x": jnp.array([3.0, 7.0, 1.0]),  # Unordered raw samples
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": False,
        },
        {
            "testcase_name": "many_samples",
            "x": jnp.array([5.2, 3.1, 8.7, 2.4, 9.9, 1.5, 7.3, 4.8, 6.1]),
            "y": jnp.array([0.1, 0.25, 0.5, 0.75, 0.9]),
            "precomputed_quantiles": False,
        },
        {
            "testcase_name": "negative_samples",
            "x": jnp.array([-5.0, 10.0, -2.0, 3.0, -8.0, 1.0]),
            "y": jnp.array([0.2, 0.5, 0.8]),
            "precomputed_quantiles": False,
        },
    )
    def test_from_values_valid_raw_samples(self, x, y, precomputed_quantiles):
        """Test that from_values creates valid instances with raw samples.

        When precomputed_quantiles=False, the raw sample data should be
        automatically converted to quantiles.

        Args:
            x: Array of raw sample values (not necessarily sorted).
            y: Array of probability levels.
            precomputed_quantiles: Flag indicating raw samples (False).
        """
        data = MetalogInputData.from_values(
            x=x, y=y, precomputed_quantiles=precomputed_quantiles
        )

        # Verify probability levels are preserved
        np.testing.assert_array_almost_equal(data.y, y)
        self.assertEqual(data.precomputed_quantiles, precomputed_quantiles)

        # Verify x has been transformed to quantiles (should be sorted)
        # The transformed x should have the same length as y
        self.assertEqual(len(data.x), len(y))

        # Verify the transformed quantiles are strictly ascending
        diffs = jnp.diff(data.x)
        self.assertTrue(jnp.all(diffs > 0))

    # Test validation: insufficient array size
    @parameterized.named_parameters(
        {
            "testcase_name": "x_too_small",
            "x": jnp.array([1.0, 2.0]),  # Only 2 elements
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "y_too_small",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.5, 0.9]),  # Only 2 elements
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "both_too_small",
            "x": jnp.array([1.0]),  # Only 1 element
            "y": jnp.array([0.5]),  # Only 1 element
            "precomputed_quantiles": True,
        },
    )
    def test_from_values_insufficient_array_size(self, x, y, precomputed_quantiles):
        """Test that from_values raises error for arrays with fewer than 3 elements.

        Args:
            x: Array with insufficient elements.
            y: Array with insufficient elements.
            precomputed_quantiles: Flag for quantile type.
        """
        with self.assertRaises(AssertionError):  # chex.assert_axis_dimension_gteq
            MetalogInputData.from_values(
                x=x, y=y, precomputed_quantiles=precomputed_quantiles
            )

    # Test validation: probability range violations
    @parameterized.named_parameters(
        {
            "testcase_name": "y_contains_zero",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.0, 0.5, 0.9]),  # Contains 0
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "y_contains_one",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.1, 0.5, 1.0]),  # Contains 1
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "y_contains_negative",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([-0.1, 0.5, 0.9]),  # Negative value
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "y_contains_value_greater_than_one",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.1, 0.5, 1.5]),  # > 1
            "precomputed_quantiles": True,
        },
    )
    def test_from_values_invalid_probability_range(self, x, y, precomputed_quantiles):
        """Test that from_values raises error for probabilities outside (0, 1).

        Args:
            x: Array of quantile values.
            y: Array with invalid probability values.
            precomputed_quantiles: Flag for quantile type.
        """
        with self.assertRaises(
            ValueError
        ):  # assert_probability_range raises ValueError
            MetalogInputData.from_values(
                x=x, y=y, precomputed_quantiles=precomputed_quantiles
            )

    # Test validation: non-ascending probability levels
    @parameterized.named_parameters(
        {
            "testcase_name": "y_duplicate_values",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.1, 0.5, 0.5]),  # Duplicate 0.5
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "y_descending",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.9, 0.5, 0.1]),  # Descending order
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "y_unsorted",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.1, 0.9, 0.5]),  # Unsorted
            "precomputed_quantiles": True,
        },
    )
    def test_from_values_non_ascending_probabilities(self, x, y, precomputed_quantiles):
        """Test that from_values raises error for non-ascending probability levels.

        Args:
            x: Array of quantile values.
            y: Array with non-ascending probabilities.
            precomputed_quantiles: Flag for quantile type.
        """
        with self.assertRaises(AssertionError):  # assert_strictly_ascending
            MetalogInputData.from_values(
                x=x, y=y, precomputed_quantiles=precomputed_quantiles
            )

    # Test validation: non-ascending quantiles (precomputed only)
    @parameterized.named_parameters(
        {
            "testcase_name": "x_duplicate_values_precomputed",
            "x": jnp.array([1.0, 5.0, 5.0]),  # Duplicate 5.0
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "x_descending_precomputed",
            "x": jnp.array([10.0, 5.0, 1.0]),  # Descending
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "x_unsorted_precomputed",
            "x": jnp.array([5.0, 1.0, 10.0]),  # Unsorted
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": True,
        },
    )
    def test_from_values_non_ascending_precomputed_quantiles(
        self, x, y, precomputed_quantiles
    ):
        """Test that from_values raises error for non-ascending precomputed quantiles.

        Args:
            x: Array with non-ascending quantile values.
            y: Array of probability levels.
            precomputed_quantiles: Must be True for this test.
        """
        with self.assertRaises(AssertionError):  # assert_strictly_ascending
            MetalogInputData.from_values(
                x=x, y=y, precomputed_quantiles=precomputed_quantiles
            )

    # Test validation: invalid data types
    @parameterized.named_parameters(
        {
            "testcase_name": "x_not_numeric",
            "x": ["a", "b", "c"],  # Strings instead of numbers
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "y_not_numeric",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": ["low", "medium", "high"],  # Strings
            "precomputed_quantiles": True,
        },
        {
            "testcase_name": "precomputed_not_bool",
            "x": jnp.array([1.0, 5.0, 10.0]),
            "y": jnp.array([0.1, 0.5, 0.9]),
            "precomputed_quantiles": 1,  # Integer instead of boolean
        },
    )
    def test_from_values_invalid_data_types(self, x, y, precomputed_quantiles):
        """Test that from_values raises error for invalid data types.

        Args:
            x: Input with potentially invalid type.
            y: Input with potentially invalid type.
            precomputed_quantiles: Input with potentially invalid type.
        """
        with self.assertRaises((AssertionError, AttributeError)):
            MetalogInputData.from_values(
                x=x, y=y, precomputed_quantiles=precomputed_quantiles
            )

    # Test immutability
    def test_instance_immutability(self):
        """Test that MetalogInputData instances are immutable."""
        data = MetalogInputData.from_values(
            x=jnp.array([1.0, 5.0, 10.0]),
            y=jnp.array([0.1, 0.5, 0.9]),
            precomputed_quantiles=True,
        )

        # Attempt to modify fields should raise error
        with self.assertRaises((AttributeError, TypeError)):
            data.x = jnp.array([2.0, 6.0, 11.0])

        with self.assertRaises((AttributeError, TypeError)):
            data.y = jnp.array([0.2, 0.6, 0.95])

        with self.assertRaises((AttributeError, TypeError)):
            data.precomputed_quantiles = False

    # Test direct instantiation is disabled
    def test_direct_instantiation_disabled(self):
        """Test that direct instantiation via __init__() raises TypeError.

        While __init__() technically accepts parameters, the __post_init__
        validation method raises TypeError when instances are not created
        through the from_values() factory method.
        """
        with self.assertRaises(TypeError):
            # This should fail due to __post_init__ validation
            MetalogInputData(
                x=jnp.array([1.0, 5.0, 10.0]),
                y=jnp.array([0.1, 0.5, 0.9]),
                precomputed_quantiles=True,
            )

    # Test quantile transformation for raw samples
    def test_quantile_transformation_for_raw_samples(self):
        """Test that raw samples are correctly transformed to quantiles.

        When precomputed_quantiles=False, the input x (raw samples) should be
        transformed to quantiles using jnp.quantile(x, y).
        """
        # Create raw sample data (unordered)
        raw_samples = jnp.array([5.0, 2.0, 8.0, 1.0, 9.0, 3.0, 7.0, 4.0, 6.0])
        y = jnp.array([0.1, 0.5, 0.9])

        # Create MetalogInputData with raw samples
        data = MetalogInputData.from_values(
            x=raw_samples, y=y, precomputed_quantiles=False
        )

        # Manually compute expected quantiles
        expected_quantiles = jnp.quantile(raw_samples, y)

        # Verify the transformation occurred correctly
        np.testing.assert_array_almost_equal(data.x, expected_quantiles)

        # Verify the transformed quantiles are strictly ascending
        diffs = jnp.diff(data.x)
        self.assertTrue(jnp.all(diffs > 0))

    # Test with DEFAULT_Y
    def test_with_default_y(self):
        """Test that MetalogInputData works with the DEFAULT_Y probability grid."""
        x_precomputed = jnp.quantile(
            jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]), DEFAULT_Y
        )

        data = MetalogInputData.from_values(
            x=x_precomputed, y=DEFAULT_Y, precomputed_quantiles=True
        )

        # Verify instance was created successfully
        self.assertEqual(len(data.x), len(DEFAULT_Y))
        self.assertEqual(len(data.y), len(DEFAULT_Y))
        np.testing.assert_array_almost_equal(data.y, DEFAULT_Y)

    # Test with very close probability values (edge case)
    def test_very_close_probability_values(self):
        """Test that very close (but still strictly ascending) probabilities work."""
        x = jnp.array([1.0, 1.001, 1.002])
        y = jnp.array([0.1, 0.1 + 1e-6, 0.1 + 2e-6])  # Very close but ascending

        # This should succeed with default tolerance
        data = MetalogInputData.from_values(x=x, y=y, precomputed_quantiles=True)

        np.testing.assert_array_almost_equal(data.x, x)
        np.testing.assert_array_almost_equal(data.y, y)

    # Test edge case: probabilities very close to boundaries
    def test_probabilities_near_boundaries(self):
        """Test probabilities very close to 0 and 1 (but still in valid range)."""
        x = jnp.array([0.001, 5.0, 999.999])
        y = jnp.array([0.001, 0.5, 0.999])  # Close to 0 and 1 but valid

        data = MetalogInputData.from_values(x=x, y=y, precomputed_quantiles=True)

        np.testing.assert_array_almost_equal(data.x, x)
        np.testing.assert_array_almost_equal(data.y, y)

    # Test with large arrays
    def test_large_arrays(self):
        """Test MetalogInputData with larger arrays."""
        n = 100
        x = jnp.sort(jnp.array(np.random.randn(n)))  # Sorted random values
        y = jnp.linspace(0.01, 0.99, n)  # 100 evenly spaced probabilities

        data = MetalogInputData.from_values(x=x, y=y, precomputed_quantiles=True)

        self.assertEqual(len(data.x), n)
        self.assertEqual(len(data.y), n)
        np.testing.assert_array_almost_equal(data.x, x)
        np.testing.assert_array_almost_equal(data.y, y)


if __name__ == "__main__":
    absltest.main()
