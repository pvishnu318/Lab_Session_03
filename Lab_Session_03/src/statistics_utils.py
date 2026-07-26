"""
statistics_utils.py
===================
Module: Descriptive Statistics (from scratch)
Lab Session 03 | 23CSE301

Implements:
    A8  - compute_mean()          : Arithmetic mean of a 1-D array.
    A8  - compute_variance()      : Population variance of a 1-D array.
    A8  - compute_std_dev()       : Population standard deviation.
    A8  - dataset_statistics()    : Column-wise mean, variance & std for a matrix.
    A9  - compare_with_numpy()    : Validates against numpy.mean / numpy.std.
    A10 - histogram_analysis()    : Histogram generation + statistics for a feature.

Reference:
    numpy.mean — https://numpy.org/doc/stable/reference/generated/numpy.mean.html
    numpy.std  — https://numpy.org/doc/stable/reference/generated/numpy.std.html
    numpy.histogram — https://numpy.org/doc/stable/reference/generated/numpy.histogram.html
"""

import numpy as np


# ---------------------------------------------------------------------------
# A8 – Mean
# ---------------------------------------------------------------------------

def compute_mean(data):
    """
    Compute the arithmetic mean of a 1-D numeric array.

        mean(X) = (1/N) × Σᵢ Xᵢ

    Parameters
    ----------
    data : array-like of float
        Input values.  Must be non-empty.

    Returns
    -------
    mean_val : float

    Raises
    ------
    ValueError
        If `data` is empty.

    Examples
    --------
    >>> compute_mean([2, 4, 4, 4, 5, 5, 7, 9])
    5.0
    """
    data = np.asarray(data, dtype=float)

    if data.size == 0:
        raise ValueError("Cannot compute mean of an empty array.")

    # Manual calculation: sum of all values divided by count
    total = float(sum(data))
    mean_val = total / len(data)
    return mean_val


# ---------------------------------------------------------------------------
# A8 – Variance
# ---------------------------------------------------------------------------

def compute_variance(data, population=True):
    """
    Compute the variance of a 1-D numeric array.

    Population variance (ddof=0):
        σ² = (1/N)   × Σᵢ (Xᵢ − μ)²

    Sample variance (ddof=1, Bessel's correction):
        s² = (1/(N-1)) × Σᵢ (Xᵢ − μ)²

    Parameters
    ----------
    data       : array-like of float
    population : bool, default=True
        If True, compute population variance (divide by N).
        If False, compute sample variance (divide by N-1).

    Returns
    -------
    var : float

    Examples
    --------
    >>> compute_variance([2, 4, 4, 4, 5, 5, 7, 9])
    4.0
    """
    data = np.asarray(data, dtype=float)

    if data.size == 0:
        raise ValueError("Cannot compute variance of an empty array.")

    mean_val    = compute_mean(data)
    n           = len(data)
    divisor     = n if population else (n - 1)

    # Sum of squared deviations from mean
    squared_deviations = sum((xi - mean_val) ** 2 for xi in data)
    var = squared_deviations / divisor
    return float(var)


# ---------------------------------------------------------------------------
# A8 – Standard Deviation
# ---------------------------------------------------------------------------

def compute_std_dev(data, population=True):
    """
    Compute the standard deviation of a 1-D numeric array.

        σ = √(σ²)   (population)
        s = √(s²)   (sample)

    Parameters
    ----------
    data       : array-like of float
    population : bool, default=True
        If True, compute population std dev (ddof=0).
        If False, compute sample std dev (ddof=1).

    Returns
    -------
    std : float

    Examples
    --------
    >>> compute_std_dev([2, 4, 4, 4, 5, 5, 7, 9])
    2.0
    """
    var = compute_variance(data, population=population)
    return float(var ** 0.5)


# ---------------------------------------------------------------------------
# A8 – Dataset (Matrix) Statistics — column-wise
# ---------------------------------------------------------------------------

def dataset_statistics(matrix, feature_names=None):
    """
    Compute column-wise mean, variance, and standard deviation for a 2-D
    numeric matrix (rows = samples, columns = features).

    Parameters
    ----------
    matrix : array-like of float, shape (n_samples, n_features)
        Numeric feature matrix.
    feature_names : list of str, optional
        Names for each column.  If None, generic labels are used.

    Returns
    -------
    stats : dict
        Keys are feature names (or "Feature_0", "Feature_1", …).
        Each value is a dict with:
            "mean"    : float
            "variance": float
            "std_dev" : float
            "min"     : float
            "max"     : float
            "count"   : int

    Examples
    --------
    >>> m = [[1, 2], [3, 4], [5, 6]]
    >>> dataset_statistics(m)
    {'Feature_0': {'mean': 3.0, 'variance': 2.67, ...}, ...}
    """
    mat = np.asarray(matrix, dtype=float)

    if mat.ndim != 2:
        raise ValueError(f"Expected 2-D matrix, got shape {mat.shape}.")

    n_samples, n_features = mat.shape

    # Default feature names if not provided
    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(n_features)]

    stats = {}
    for col_idx, feat_name in enumerate(feature_names):
        col_data = mat[:, col_idx]
        # Skip columns with NaN (drop NaN before computing)
        col_data_clean = col_data[~np.isnan(col_data)]

        if col_data_clean.size == 0:
            stats[feat_name] = {
                "mean": float("nan"), "variance": float("nan"),
                "std_dev": float("nan"), "min": float("nan"),
                "max": float("nan"), "count": 0,
            }
            continue

        stats[feat_name] = {
            "mean"    : compute_mean(col_data_clean),
            "variance": compute_variance(col_data_clean),
            "std_dev" : compute_std_dev(col_data_clean),
            "min"     : float(col_data_clean.min()),
            "max"     : float(col_data_clean.max()),
            "count"   : int(col_data_clean.size),
        }

    return stats


# ---------------------------------------------------------------------------
# A9 – Compare with NumPy
# ---------------------------------------------------------------------------

def compare_with_numpy(matrix, feature_names=None):
    """
    Validate custom ``dataset_statistics()`` against ``numpy.mean()`` and
    ``numpy.std()``.

    Parameters
    ----------
    matrix : array-like of float, shape (n_samples, n_features)
    feature_names : list of str, optional

    Returns
    -------
    comparison : dict
        {feature_name: {
            "mean_custom", "mean_numpy", "mean_match",
            "std_custom",  "std_numpy",  "std_match",
        }}
    """
    mat = np.asarray(matrix, dtype=float)

    if mat.ndim != 2:
        raise ValueError(f"Expected 2-D matrix, got shape {mat.shape}.")

    n_features = mat.shape[1]
    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(n_features)]

    # Custom statistics
    custom_stats = dataset_statistics(mat, feature_names)

    # NumPy reference: axis=0 → compute along rows (per column)
    numpy_means = np.nanmean(mat, axis=0)   # shape (n_features,)
    numpy_stds  = np.nanstd(mat,  axis=0)   # shape (n_features,), population std (ddof=0)

    comparison = {}
    for col_idx, feat_name in enumerate(feature_names):
        c_mean = custom_stats[feat_name]["mean"]
        c_std  = custom_stats[feat_name]["std_dev"]
        n_mean = float(numpy_means[col_idx])
        n_std  = float(numpy_stds[col_idx])

        comparison[feat_name] = {
            "mean_custom": c_mean,
            "mean_numpy" : n_mean,
            "mean_match" : abs(c_mean - n_mean) < 1e-9,
            "std_custom" : c_std,
            "std_numpy"  : n_std,
            "std_match"  : abs(c_std - n_std) < 1e-9,
        }

    return comparison


# ---------------------------------------------------------------------------
# A10 – Histogram Analysis
# ---------------------------------------------------------------------------

def histogram_analysis(feature_values, n_bins=10, feature_name="Feature"):
    """
    Generate a histogram for a numeric feature and compute descriptive
    statistics from the binned data.

    Parameters
    ----------
    feature_values : array-like of float
        1-D array of numeric values for a single feature.
    n_bins : int, default=10
        Number of histogram buckets (bins).
    feature_name : str
        Name of the feature (used for labelling).

    Returns
    -------
    hist_data : dict
        {
          "bins"       : list of float — Left edges of each bin.
          "counts"     : list of int   — Frequency (count) in each bin.
          "bin_edges"  : list of float — All bin boundaries (length = n_bins+1).
          "mean"       : float — Mean of raw values.
          "variance"   : float — Variance of raw values.
          "std_dev"    : float — Std dev of raw values.
          "feature_name": str
        }
    """
    values = np.asarray(feature_values, dtype=float)
    values_clean = values[~np.isnan(values)]

    # Generate histogram using numpy (returns counts and bin edges)
    counts, bin_edges = np.histogram(values_clean, bins=n_bins)

    # Bin left edges (exclude the last right edge)
    bin_left_edges = bin_edges[:-1].tolist()

    hist_data = {
        "bins"        : bin_left_edges,
        "counts"      : counts.tolist(),
        "bin_edges"   : bin_edges.tolist(),
        "mean"        : compute_mean(values_clean),
        "variance"    : compute_variance(values_clean),
        "std_dev"     : compute_std_dev(values_clean),
        "feature_name": feature_name,
        "n_bins"      : n_bins,
        "n_samples"   : len(values_clean),
    }

    return hist_data
