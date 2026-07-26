"""
clustering.py
=============
Module: K-Means Clustering Algorithm (from scratch)
Lab Session 03 | 23CSE301

Implements:
    A11 - initialize_centroids()  : Random centroid initialisation (k-means++).
    A11 - assign_clusters()       : Assign each point to nearest centroid.
    A11 - update_centroids()      : Recompute centroids as cluster means.
    A11 - kmeans()                : Full K-Means algorithm with convergence check.
    A11 - evaluate_clustering()   : Inertia (WCSS) and cluster sizes.
    A11 - elbow_method()          : Inertia vs k plot data for optimal k selection.

Reference:
    PANG-NING TAN, MICHAEL STEINBACH & VIPIN KUMAR,
    "Introduction to Data Mining", Pearson, 2nd Ed., Section 8.2.

    Algorithm Details (from textbook):
        1. Select K initial centroids (randomly or via k-means++).
        2. REPEAT
             a. Form K clusters by assigning each point to its closest centroid.
             b. Recompute centroid of each cluster.
           UNTIL centroids do not change (or max iterations reached).
"""

import numpy as np
from src.distance import minkowski_distance


# ---------------------------------------------------------------------------
# Centroid Initialisation
# ---------------------------------------------------------------------------

def initialize_centroids(data, k, method="kmeans++", random_seed=42):
    """
    Select K initial centroids from the data.

    Two methods are supported:
        "random"    : Pick k unique rows at random.
        "kmeans++"  : K-Means++ smart initialisation — reduces number of
                      iterations to convergence and avoids poor initialisations.

    K-Means++ algorithm (Arthur & Vassilvitskii, 2007):
        1. Choose the first centroid uniformly at random from the data points.
        2. For each subsequent centroid, choose the next data point with
           probability proportional to its squared distance to the nearest
           already-chosen centroid.  This spreads centroids apart, reducing
           the chance of a poor local optimum.

    Parameters
    ----------
    data        : numpy.ndarray, shape (n_samples, n_features)
    k           : int — Number of clusters.
    method      : {"random", "kmeans++"}, default="kmeans++"
    random_seed : int, default=42

    Returns
    -------
    centroids : numpy.ndarray, shape (k, n_features)

    Raises
    ------
    ValueError
        If k > n_samples or method is invalid.
    """
    rng  = np.random.RandomState(random_seed)
    data = np.asarray(data, dtype=float)
    n_samples, n_features = data.shape

    if k > n_samples:
        raise ValueError(f"k ({k}) cannot exceed number of samples ({n_samples}).")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")

    if method == "random":
        # Simple random selection without replacement
        indices   = rng.choice(n_samples, size=k, replace=False)
        centroids = data[indices].copy()

    elif method == "kmeans++":
        centroids = []

        # Step 1: Choose first centroid uniformly at random
        first_idx = rng.randint(0, n_samples)
        centroids.append(data[first_idx].copy())

        # Step 2: Choose remaining centroids with distance-squared weighting
        for _ in range(k - 1):
            # Distance from each point to the nearest already-chosen centroid
            min_sq_dists = np.array([
                min(
                    minkowski_distance(point, c, p=2) ** 2
                    for c in centroids
                )
                for point in data
            ])

            # Probability proportional to squared distance
            total_dist    = min_sq_dists.sum()
            probabilities = min_sq_dists / total_dist

            # Sample next centroid according to probabilities
            next_idx = rng.choice(n_samples, p=probabilities)
            centroids.append(data[next_idx].copy())

        centroids = np.array(centroids)

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'random' or 'kmeans++'.")

    return centroids


# ---------------------------------------------------------------------------
# Cluster Assignment
# ---------------------------------------------------------------------------

def assign_clusters(data, centroids, p=2):
    """
    Assign each data point to the nearest centroid using Minkowski distance.

    Parameters
    ----------
    data      : numpy.ndarray, shape (n_samples, n_features)
    centroids : numpy.ndarray, shape (k, n_features)
    p         : int, default=2 — Distance order (2 = Euclidean).

    Returns
    -------
    labels : numpy.ndarray of int, shape (n_samples,)
        Cluster index (0 to k-1) for each data point.
    """
    data      = np.asarray(data,      dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    labels    = np.empty(len(data), dtype=int)

    for i, point in enumerate(data):
        # Compute distance from this point to every centroid
        distances = [minkowski_distance(point, centroid, p=p)
                     for centroid in centroids]
        # Assign to the nearest centroid
        labels[i] = int(np.argmin(distances))

    return labels


# ---------------------------------------------------------------------------
# Centroid Update
# ---------------------------------------------------------------------------

def update_centroids(data, labels, k):
    """
    Recompute each centroid as the mean of all points assigned to it.

    If a cluster becomes empty (no points assigned), the centroid is
    retained at its previous value — the cluster is effectively dormant.

    Parameters
    ----------
    data   : numpy.ndarray, shape (n_samples, n_features)
    labels : numpy.ndarray of int, shape (n_samples,)
    k      : int — Number of clusters.

    Returns
    -------
    new_centroids : numpy.ndarray, shape (k, n_features)
    cluster_sizes : list of int — Number of points per cluster.
    """
    data   = np.asarray(data, dtype=float)
    n_features = data.shape[1]
    new_centroids = np.zeros((k, n_features), dtype=float)
    cluster_sizes = []

    for cluster_id in range(k):
        # Select all points belonging to this cluster
        cluster_points = data[labels == cluster_id]
        cluster_sizes.append(len(cluster_points))

        if len(cluster_points) == 0:
            # Dormant cluster — keep centroid at zero (will be handled on next iter)
            new_centroids[cluster_id] = np.zeros(n_features)
        else:
            # New centroid = arithmetic mean of cluster members (column-wise)
            new_centroids[cluster_id] = cluster_points.mean(axis=0)

    return new_centroids, cluster_sizes


# ---------------------------------------------------------------------------
# A11 – Full K-Means Algorithm
# ---------------------------------------------------------------------------

def kmeans(data, k, max_iterations=300, tolerance=1e-4,
           init_method="kmeans++", distance_order=2, random_seed=42):
    """
    K-Means clustering algorithm.

    Algorithm (Tan, Steinbach & Kumar, Section 8.2):
        1. Initialise K centroids (random or k-means++).
        2. REPEAT
             a. Assign each point to the nearest centroid.
             b. Recompute centroids as cluster means.
             c. Check convergence: if centroid shift < tolerance → stop.
           UNTIL convergence OR max_iterations reached.

    Parameters
    ----------
    data            : array-like of float, shape (n_samples, n_features)
    k               : int — Number of clusters.
    max_iterations  : int, default=300 — Maximum number of E–M iterations.
    tolerance       : float, default=1e-4
        Convergence threshold: algorithm stops when the maximum shift of any
        centroid (Euclidean distance) is less than `tolerance`.
    init_method     : {"random", "kmeans++"}, default="kmeans++"
    distance_order  : int, default=2 — Minkowski order for distance computation.
    random_seed     : int, default=42

    Returns
    -------
    result : dict
        {
          "labels"          : numpy.ndarray of int — Cluster assignment per sample.
          "centroids"       : numpy.ndarray — Final centroid coordinates.
          "inertia"         : float — Within-cluster sum of squares (WCSS).
          "n_iterations"    : int   — Number of iterations until convergence.
          "converged"       : bool  — True if tolerance was reached.
          "history"         : list  — Inertia value after each iteration.
          "cluster_sizes"   : list  — Number of samples per cluster.
          "centroid_history": list  — Centroid array after each iteration.
        }

    Raises
    ------
    ValueError
        If k ≤ 0 or k > n_samples.
    """
    data = np.asarray(data, dtype=float)

    # Step 1 – Initialise centroids
    centroids = initialize_centroids(data, k,
                                     method=init_method,
                                     random_seed=random_seed)

    history          = []          # Inertia per iteration
    centroid_history = [centroids.copy()]
    converged        = False

    for iteration in range(max_iterations):

        # Step 2a – Assignment step: assign each point to nearest centroid
        labels = assign_clusters(data, centroids, p=distance_order)

        # Step 2b – Update step: recompute centroids
        new_centroids, cluster_sizes = update_centroids(data, labels, k)

        # Track inertia (Within-Cluster Sum of Squares)
        inertia = _compute_inertia(data, labels, new_centroids, p=distance_order)
        history.append(inertia)
        centroid_history.append(new_centroids.copy())

        # Step 2c – Convergence check: measure maximum centroid shift
        centroid_shift = np.max([
            minkowski_distance(centroids[j], new_centroids[j], p=2)
            for j in range(k)
        ])

        centroids = new_centroids

        if centroid_shift < tolerance:
            converged = True
            break

    # Final cluster assignment with converged centroids
    labels = assign_clusters(data, centroids, p=distance_order)
    _, cluster_sizes = update_centroids(data, labels, k)
    inertia = _compute_inertia(data, labels, centroids, p=distance_order)

    return {
        "labels"          : labels,
        "centroids"       : centroids,
        "inertia"         : inertia,
        "n_iterations"    : iteration + 1,
        "converged"       : converged,
        "history"         : history,
        "cluster_sizes"   : cluster_sizes,
        "centroid_history": centroid_history,
    }


# ---------------------------------------------------------------------------
# Inertia (WCSS) Calculation
# ---------------------------------------------------------------------------

def _compute_inertia(data, labels, centroids, p=2):
    """
    Compute Within-Cluster Sum of Squares (WCSS / Inertia).

    WCSS = Σₖ Σᵢ∈Cₖ d(Xᵢ, μₖ)²

    where μₖ is the centroid of cluster k and d(·,·) is Euclidean distance.

    Parameters
    ----------
    data      : numpy.ndarray
    labels    : numpy.ndarray of int
    centroids : numpy.ndarray
    p         : int — Minkowski order.

    Returns
    -------
    inertia : float
    """
    inertia = 0.0
    for i, point in enumerate(data):
        cluster_centroid = centroids[labels[i]]
        dist = minkowski_distance(point, cluster_centroid, p=p)
        inertia += dist ** 2
    return float(inertia)


# ---------------------------------------------------------------------------
# Clustering Evaluation
# ---------------------------------------------------------------------------

def evaluate_clustering(data, labels, centroids):
    """
    Compute clustering quality metrics.

    Parameters
    ----------
    data      : numpy.ndarray
    labels    : numpy.ndarray of int
    centroids : numpy.ndarray

    Returns
    -------
    metrics : dict
        {
          "inertia"      : float — WCSS.
          "cluster_sizes": list  — Samples per cluster.
          "n_clusters"   : int
          "n_samples"    : int
        }
    """
    data      = np.asarray(data,      dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    k         = len(centroids)

    inertia       = _compute_inertia(data, labels, centroids)
    _, cluster_sz = update_centroids(data, labels, k)

    return {
        "inertia"      : inertia,
        "cluster_sizes": cluster_sz,
        "n_clusters"   : k,
        "n_samples"    : len(data),
    }


# ---------------------------------------------------------------------------
# Elbow Method — Optimal k Selection
# ---------------------------------------------------------------------------

def elbow_method(data, k_range=None, max_iterations=300,
                 random_seed=42):
    """
    Run K-Means for a range of k values and return inertia for each k.

    The resulting "elbow curve" plot helps identify the optimal number of
    clusters: the point where additional clusters yield diminishing returns
    in inertia reduction.

    Parameters
    ----------
    data         : array-like of float, shape (n_samples, n_features)
    k_range      : iterable of int, default=range(2, 11)
    max_iterations: int

    Returns
    -------
    k_values  : list of int
    inertias  : list of float
    """
    if k_range is None:
        k_range = range(2, 11)

    k_values = list(k_range)
    inertias = []

    for k in k_values:
        result   = kmeans(data, k=k,
                          max_iterations=max_iterations,
                          random_seed=random_seed)
        inertias.append(result["inertia"])

    return k_values, inertias
