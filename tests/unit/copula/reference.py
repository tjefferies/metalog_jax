# Copyright: Travis Jefferies 2026
"""Test-only NumPy and scipy reference implementations for metalog_jax.copula.

The copula tests compare the library's JAX results against the independent
references in this module. They are written with NumPy and scipy, and exist
only for tests: nothing in ``metalog_jax/`` may import this module.
"""
