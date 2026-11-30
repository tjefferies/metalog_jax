"""Real-world benchmark: a metalog fit to every location-month of real datasets.

The data are zarr stores on a Runpod volume, grouped by location and month. Each
run fits one dataset on one or more GPU pods with the OLS-first, Feasible-fallback
grid, writes the fits to RocksDB, and reports on them; see README.md.
"""
