"""
distance.py
===========
Module: Distance & Similarity Metrics
Lab Session 03 | 23CSE301

Implements:
    A4 - minkowski_distance()   : Generalized Minkowski distance (p-norm).
                                  p=1 → Manhattan, p=2 → Euclidean, p→∞ → Chebyshev.
    A5 - distance_vs_p()        : Computes Minkowski distance for p = 1 … p_max.
    A6 - compare_with_scipy()   : Compares custom implementation vs scipy reference.
    A7 - dot_product()          : Dot (inner) product of two vectors.
    A7 - euclidean_norm()       : Euclidean (L2) norm of a vector.
    A7 - compare_with_numpy()   : Validates custom dot/norm against numpy.

Reference:
    scipy.spatial.distance.minkowski — https://docs.scipy.org/doc/
    Minkowski metric definition: d(A,B) = (Σ|aᵢ-bᵢ|ᵖ)^(1/p)
"""

import numpy as np


# ---------------------------------------------------------------------------
# A4 – Generalized Minkowski Distance
# ---------------------------------------------------------------------------

def minkowski_distance(vector_a, vector_b, p=2):
    """
    Calculate the Minkowski distance of order *p* between two vectors.

    The Minkowski distance is a generalised metric defined as:

        d(A, B) = ( Σᵢ |Aᵢ − Bᵢ|ᵖ )^(1/p)

    Special cases:
        p = 1  →  Manhattan  distance  (city-block / L1 norm)
        p = 2  →  Euclidean  distance  (straight-line / L2 norm)
        p → ∞  →  Chebyshev  distance  (max-norm)

    Parameters
    ----------
    vector_a : array-like of float, shape (n,)
        First feature vector in R^n.
    vector_b : array-like of float, shape (n,)
        Second feature vector in R^n (must be same length as `vector_a`).
    p : int or float, default=2
        The order of the distance norm.  Must satisfy p ≥ 1.

    Returns
    -------
    distance : float
        Minkowski distance between the two vectors.

    Raises
    ------
    ValueError
        If the vectors have different lengths, or if p < 1.

    Examples
    --------
    >>> minkowski_distance([0, 0], [3, 4], p=2)
    5.0
    >>> minkowski_distance([0, 0], [3, 4], p=1)
    7.0
    """
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    # Input validation
    if a.shape != b.shape:
        raise ValueError(
            f"Vectors must have the same shape. Got {a.shape} and {b.shape}."
        )
    if p < 1:
        raise ValueError(f"Order p must be ≥ 1. Got p={p}.")

    # Compute element-wise absolute differences raised to the p-th power
    differences  = np.abs(a - b)
    powered_sum  = np.sum(differences ** p)
    distance     = powered_sum ** (1.0 / p)

    return float(distance)


# ---------------------------------------------------------------------------
# A5 – Distance vs. Order p (for plotting)
# ---------------------------------------------------------------------------

def distance_vs_p(vector_a, vector_b, p_max=10):
    """
    Compute the Minkowski distance between two vectors for each order
    p ∈ {1, 2, …, p_max}.

    Used to study how the choice of distance metric (Manhattan, Euclidean,
    higher-order norms) affects the measured distance between the same
    pair of points.

    Parameters
    ----------
    vector_a : array-like of float
        First feature vector.
    vector_b : array-like of float
        Second feature vector (same length as `vector_a`).
    p_max : int, default=10
        Maximum order of the Minkowski norm to evaluate.

    Returns
    -------
    p_values   : list of int    [1, 2, …, p_max]
    distances  : list of float  Distance for each p value.

    Examples
    --------
    >>> p_vals, dists = distance_vs_p([0, 0], [3, 4], p_max=5)
    >>> p_vals
    [1, 2, 3, 4, 5]
    """
    p_values  = list(range(1, p_max + 1))
    distances = [minkowski_distance(vector_a, vector_b, p=p) for p in p_values]
    return p_values, distances


# ---------------------------------------------------------------------------
# A6 – Compare custom implementation with scipy
# ---------------------------------------------------------------------------

def compare_with_scipy(vector_a, vector_b, p_values=None):
    """
    Compare the custom Minkowski distance implementation against
    ``scipy.spatial.distance.minkowski()`` for a range of p values.

    Parameters
    ----------
    vector_a : array-like of float
        First feature vector.
    vector_b : array-like of float
        Second feature vector.
    p_values : list of int, optional
        Orders of the Minkowski distance to compare.
        Defaults to [1, 2, 3, 4, 5].

    Returns
    -------
    comparison_table : list of dict
        Each entry contains:
            "p"         : int   — Order p.
            "custom"    : float — Distance from custom implementation.
            "scipy"     : float — Distance from scipy.
            "diff"      : float — |custom - scipy|.
            "match"     : bool  — True if |diff| < 1e-9.
    """
    from scipy.spatial.distance import minkowski as scipy_minkowski

    if p_values is None:
        p_values = [1, 2, 3, 4, 5]

    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    comparison_table = []
    for p in p_values:
        custom_dist = minkowski_distance(a, b, p=p)
        scipy_dist  = float(scipy_minkowski(a, b, p=p))
        diff        = abs(custom_dist - scipy_dist)
        comparison_table.append({
            "p"     : p,
            "custom": custom_dist,
            "scipy" : scipy_dist,
            "diff"  : diff,
            "match" : diff < 1e-9,
        })

    return comparison_table


# ---------------------------------------------------------------------------
# A7 – Dot Product
# ---------------------------------------------------------------------------

def dot_product(vector_a, vector_b):
    """
    Compute the dot (inner) product of two N-dimensional vectors A and B.

    The dot product is defined as:

        A · B = Σᵢ Aᵢ × Bᵢ

    Geometrically: A · B = |A| × |B| × cos(θ), where θ is the angle
    between the vectors.

    Parameters
    ----------
    vector_a : array-like of float, shape (n,)
    vector_b : array-like of float, shape (n,)

    Returns
    -------
    product : float

    Raises
    ------
    ValueError
        If the vectors have different lengths.

    Examples
    --------
    >>> dot_product([1, 2, 3], [4, 5, 6])
    32.0
    """
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    if a.shape != b.shape:
        raise ValueError(
            f"Vectors must have the same length. Got {a.shape} and {b.shape}."
        )

    # Manual element-wise multiplication and summation
    product = float(sum(ai * bi for ai, bi in zip(a, b)))
    return product


# ---------------------------------------------------------------------------
# A7 – Euclidean Norm (L2 Norm)
# ---------------------------------------------------------------------------

def euclidean_norm(vector):
    """
    Compute the Euclidean (L2) norm of a vector V.

    The Euclidean norm is defined as:

        ||V|| = √( Σᵢ Vᵢ² )

    It represents the straight-line length of the vector from the origin.

    Parameters
    ----------
    vector : array-like of float, shape (n,)

    Returns
    -------
    norm : float

    Examples
    --------
    >>> euclidean_norm([3, 4])
    5.0
    """
    v = np.asarray(vector, dtype=float)

    # Manual computation: square each element, sum, take square root
    norm = float(sum(vi ** 2 for vi in v) ** 0.5)
    return norm


# ---------------------------------------------------------------------------
# A7 – Compare custom dot/norm with NumPy
# ---------------------------------------------------------------------------

def compare_with_numpy(vector_a, vector_b):
    """
    Validate custom ``dot_product()`` and ``euclidean_norm()`` implementations
    against NumPy reference functions.

    Parameters
    ----------
    vector_a : array-like of float
    vector_b : array-like of float

    Returns
    -------
    report : dict
        Contains:
            "dot_custom"   : float — Custom dot product.
            "dot_numpy"    : float — numpy.dot result.
            "dot_match"    : bool  — True if results agree to 1e-9.
            "norm_a_custom": float — Custom norm of A.
            "norm_a_numpy" : float — numpy.linalg.norm of A.
            "norm_a_match" : bool
            "norm_b_custom": float — Custom norm of B.
            "norm_b_numpy" : float — numpy.linalg.norm of B.
            "norm_b_match" : bool
    """
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    # Custom calculations
    dot_c   = dot_product(a, b)
    norm_a_c = euclidean_norm(a)
    norm_b_c = euclidean_norm(b)

    # NumPy reference calculations
    dot_n    = float(np.dot(a, b))
    norm_a_n = float(np.linalg.norm(a))
    norm_b_n = float(np.linalg.norm(b))

    report = {
        "dot_custom"    : dot_c,
        "dot_numpy"     : dot_n,
        "dot_match"     : abs(dot_c - dot_n) < 1e-9,
        "norm_a_custom" : norm_a_c,
        "norm_a_numpy"  : norm_a_n,
        "norm_a_match"  : abs(norm_a_c - norm_a_n) < 1e-9,
        "norm_b_custom" : norm_b_c,
        "norm_b_numpy"  : norm_b_n,
        "norm_b_match"  : abs(norm_b_c - norm_b_n) < 1e-9,
    }

    return report
