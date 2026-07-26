"""
visualization.py
================
Module: Plotting and Visualization Utilities
Lab Session 03 | 23CSE301

Provides:
    plot_distance_vs_p()      : A5  – Line plot of Minkowski distance vs. p.
    plot_histogram()          : A10 – Feature histogram with statistics overlay.
    plot_cluster_scatter()    : A11 – 2-D scatter plot of clustered data.
    plot_elbow_curve()        : A11 – Elbow method (Inertia vs. k).
    plot_centroid_convergence(): A11 – Inertia per iteration (convergence trace).
    plot_comparison_table()   : A6/A9 – Bar chart for custom vs. library comparison.
    save_figure()             : Save any current matplotlib figure to disk.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")              # Non-interactive backend (saves files)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


# ─── Global Style ──────────────────────────────────────────────────────────────

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "plots"
)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Colour palette
PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B2", "#937860", "#DA8BC3", "#8C8C8C",
    "#CCB974", "#64B5CD",
]

plt.rcParams.update({
    "figure.dpi"      : 150,
    "font.family"     : "DejaVu Sans",
    "axes.titlesize"  : 14,
    "axes.labelsize"  : 12,
    "xtick.labelsize" : 10,
    "ytick.labelsize" : 10,
    "legend.fontsize" : 10,
    "lines.linewidth" : 2,
    "axes.grid"       : True,
    "grid.alpha"      : 0.3,
})


# ─── Helper ───────────────────────────────────────────────────────────────────

def save_figure(filename, tight=True):
    """
    Save the current matplotlib figure to ``results/plots/<filename>``.

    Parameters
    ----------
    filename : str   e.g. "distance_vs_p.png"
    tight    : bool  Whether to apply tight_layout before saving.

    Returns
    -------
    filepath : str — Full absolute path where the file was saved.
    """
    if tight:
        plt.tight_layout()
    filepath = os.path.join(RESULTS_DIR, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    return filepath


# ─── A5: Distance vs. p ───────────────────────────────────────────────────────

def plot_distance_vs_p(p_values, distances, vec_a_label="A", vec_b_label="B",
                       save=True, filename="a5_distance_vs_p.png"):
    """
    Plot Minkowski distance between two vectors as p varies from 1 to p_max.

    Parameters
    ----------
    p_values : list of int     — Orders of the Minkowski norm.
    distances: list of float   — Corresponding distances.
    save     : bool            — Save figure to file.
    filename : str             — Output filename.

    Returns
    -------
    filepath : str or None
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(p_values, distances, marker="o", color=PALETTE[0], linewidth=2.5,
            markersize=7, markerfacecolor="white", markeredgewidth=2)

    # Annotate Manhattan (p=1) and Euclidean (p=2)
    for p_label, label in [(1, "Manhattan\n(p=1)"), (2, "Euclidean\n(p=2)")]:
        if p_label in p_values:
            idx = p_values.index(p_label)
            ax.annotate(label,
                        xy=(p_label, distances[idx]),
                        xytext=(p_label + 0.4, distances[idx] + 0.5),
                        fontsize=9, color=PALETTE[1],
                        arrowprops=dict(arrowstyle="->", color=PALETTE[1]))

    ax.set_title(f"Minkowski Distance vs. Order p\n(Vectors {vec_a_label} & {vec_b_label})",
                 fontweight="bold")
    ax.set_xlabel("Minkowski Order p")
    ax.set_ylabel("Distance d(A, B)")
    ax.set_xticks(p_values)

    if save:
        return save_figure(filename)
    plt.show()
    return None


# ─── A10: Histogram ───────────────────────────────────────────────────────────

def plot_histogram(hist_data, save=True, filename="a10_histogram.png"):
    """
    Plot a feature histogram with mean and std-dev overlay lines.

    Parameters
    ----------
    hist_data : dict — Output of ``statistics_utils.histogram_analysis()``.
    save      : bool
    filename  : str

    Returns
    -------
    filepath : str or None
    """
    feature_name = hist_data.get("feature_name", "Feature")
    bin_edges    = hist_data["bin_edges"]
    counts       = hist_data["counts"]
    mean_val     = hist_data["mean"]
    std_val      = hist_data["std_dev"]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        hist_data["bins"],
        counts,
        width  = [bin_edges[i+1] - bin_edges[i] for i in range(len(bin_edges)-1)],
        align  = "edge",
        color  = PALETTE[0],
        alpha  = 0.75,
        edgecolor="white",
        linewidth=0.8,
        label  = "Frequency",
    )

    # Mean line
    ax.axvline(mean_val, color=PALETTE[2], linestyle="--", linewidth=2,
               label=f"Mean = {mean_val:.2f}")
    # ±1 std deviation shading
    ax.axvline(mean_val - std_val, color=PALETTE[3], linestyle=":", linewidth=1.5,
               label=f"±1 Std Dev ({std_val:.2f})")
    ax.axvline(mean_val + std_val, color=PALETTE[3], linestyle=":", linewidth=1.5)
    ax.axvspan(mean_val - std_val, mean_val + std_val,
               alpha=0.08, color=PALETTE[3])

    ax.set_title(f"Histogram – {feature_name}\n"
                 f"(n={hist_data['n_samples']}, bins={hist_data['n_bins']})",
                 fontweight="bold")
    ax.set_xlabel(feature_name)
    ax.set_ylabel("Frequency")
    ax.legend()

    if save:
        return save_figure(filename)
    plt.show()
    return None


# ─── A11: Cluster Scatter ─────────────────────────────────────────────────────

def plot_cluster_scatter(data, labels, centroids, feature_names=None,
                         feat_x=0, feat_y=1, title="K-Means Clustering",
                         save=True, filename="a11_kmeans_scatter.png"):
    """
    2-D scatter plot of clustered data (projecting onto two features).

    Parameters
    ----------
    data         : numpy.ndarray, shape (n_samples, n_features)
    labels       : numpy.ndarray of int
    centroids    : numpy.ndarray, shape (k, n_features)
    feature_names: list of str, optional
    feat_x, feat_y: int — Column indices to use as X and Y axes.
    save         : bool
    filename     : str
    """
    data      = np.asarray(data)
    centroids = np.asarray(centroids)
    k         = len(centroids)

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(data.shape[1])]

    fig, ax = plt.subplots(figsize=(9, 6))

    for cluster_id in range(k):
        mask = labels == cluster_id
        ax.scatter(
            data[mask, feat_x], data[mask, feat_y],
            c=PALETTE[cluster_id % len(PALETTE)],
            s=35, alpha=0.65, edgecolors="none",
            label=f"Cluster {cluster_id}"
        )

    # Plot centroids as large star markers
    ax.scatter(
        centroids[:, feat_x], centroids[:, feat_y],
        marker="*", s=280, c="black", zorder=5, label="Centroids"
    )
    for j in range(k):
        ax.annotate(f"C{j}",
                    xy=(centroids[j, feat_x], centroids[j, feat_y]),
                    fontsize=9, fontweight="bold", ha="center", va="bottom",
                    xytext=(0, 8), textcoords="offset points")

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(feature_names[feat_x])
    ax.set_ylabel(feature_names[feat_y])
    ax.legend(loc="best")

    if save:
        return save_figure(filename)
    plt.show()
    return None


# ─── A11: Elbow Curve ─────────────────────────────────────────────────────────

def plot_elbow_curve(k_values, inertias, optimal_k=None,
                     save=True, filename="a11_elbow_curve.png"):
    """
    Plot Inertia (WCSS) vs. number of clusters for the Elbow Method.

    Parameters
    ----------
    k_values  : list of int
    inertias  : list of float
    optimal_k : int or None — Highlight the suggested optimal k.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(k_values, inertias, marker="o", color=PALETTE[0], linewidth=2.5,
            markersize=8, markerfacecolor="white", markeredgewidth=2)

    if optimal_k is not None and optimal_k in k_values:
        idx = k_values.index(optimal_k)
        ax.axvline(optimal_k, color=PALETTE[1], linestyle="--", linewidth=1.5,
                   label=f"Optimal k = {optimal_k}")
        ax.scatter([optimal_k], [inertias[idx]],
                   s=150, color=PALETTE[1], zorder=5)
        ax.legend()

    ax.set_title("Elbow Method — Optimal Number of Clusters", fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_xticks(k_values)

    if save:
        return save_figure(filename)
    plt.show()
    return None


# ─── A11: Convergence Trace ───────────────────────────────────────────────────

def plot_centroid_convergence(history, save=True, filename="a11_convergence.png"):
    """
    Plot inertia per iteration to visualise K-Means convergence.

    Parameters
    ----------
    history : list of float — Inertia values from ``kmeans()["history"]``.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    iterations = list(range(1, len(history) + 1))
    ax.plot(iterations, history, marker="s", color=PALETTE[2], linewidth=2.5,
            markersize=6)

    ax.set_title("K-Means Convergence — Inertia per Iteration", fontweight="bold")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_xticks(iterations)

    if save:
        return save_figure(filename)
    plt.show()
    return None


# ─── Comparison Bar Chart (A6 & A9) ───────────────────────────────────────────

def plot_comparison_bar(labels, custom_vals, library_vals,
                        title="Custom vs. Library Comparison",
                        y_label="Value", save=True,
                        filename="comparison_bar.png"):
    """
    Side-by-side bar chart comparing custom implementation values against
    library (scipy / numpy) reference values.

    Parameters
    ----------
    labels      : list of str   — Category labels on X-axis.
    custom_vals : list of float — Values from custom implementation.
    library_vals: list of float — Values from library.
    title       : str
    y_label     : str
    """
    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), 5))

    bars1 = ax.bar(x - width/2, custom_vals,  width, label="Custom",  color=PALETTE[0], alpha=0.85)
    bars2 = ax.bar(x + width/2, library_vals, width, label="Library", color=PALETTE[1], alpha=0.85)

    # Label bar heights
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + abs(h)*0.01,
                f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + abs(h)*0.01,
                f"{h:.4f}", ha="center", va="bottom", fontsize=8)

    ax.set_title(title, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(y_label)
    ax.legend()

    if save:
        return save_figure(filename)
    plt.show()
    return None


# ─── Encoding Dimensionality Summary ──────────────────────────────────────────

def plot_dimensionality_comparison(original_shape, label_shape, ohe_shape,
                                   save=True, filename="a3_dimensionality.png"):
    """
    Bar chart showing how encoding changes feature dimensionality.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    names  = ["Original", "Label Encoded", "One-Hot Encoded"]
    n_cols = [original_shape[1], label_shape[1], ohe_shape[1]]
    colors = [PALETTE[0], PALETTE[2], PALETTE[1]]

    bars = ax.bar(names, n_cols, color=colors, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, n_cols):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(val), ha="center", va="bottom", fontweight="bold")

    ax.set_title("Feature Dimensionality After Encoding", fontweight="bold")
    ax.set_ylabel("Number of Features (Columns)")

    if save:
        return save_figure(filename)
    plt.show()
    return None
