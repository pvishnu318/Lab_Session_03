"""
main.py
=======
Lab Session 03 | 23CSE301
Data Mining: Encoding, Distance, Statistics & K-Means Clustering

Entry-point script.  Runs ALL experiments A1–A11 on:
  1. marketing_campaign dataset
  2. IRCTC Stock Price dataset  (project dataset)

Outputs:
  - Console results (clearly labelled)
  - Plots saved to  results/plots/
  - CSV summaries  to results/outputs/

Usage:
    python main.py

Dependencies:
    pandas, numpy, scipy, scikit-learn, matplotlib
    (all listed in requirements.txt)
"""

import os
import sys
import warnings

import numpy  as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─── Add project root to path ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ─── Import project modules ───────────────────────────────────────────────────
from src.encoders       import (label_encode, one_hot_encode,
                                 encode_dataframe, identify_feature_types)
from src.distance       import (minkowski_distance, distance_vs_p,
                                 compare_with_scipy, dot_product,
                                 euclidean_norm, compare_with_numpy as dnp)
from src.statistics_utils import (compute_mean, compute_variance, compute_std_dev,
                                   dataset_statistics, compare_with_numpy as snp,
                                   histogram_analysis)
from src.clustering     import (kmeans, evaluate_clustering, elbow_method)
from src.visualization  import (plot_distance_vs_p, plot_histogram,
                                 plot_cluster_scatter, plot_elbow_curve,
                                 plot_centroid_convergence,
                                 plot_comparison_bar,
                                 plot_dimensionality_comparison,
                                 RESULTS_DIR)

# ─── Output directory ─────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# UTILITY HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def separator(title, char="=", width=70):
    """Print a clearly labelled section separator."""
    border = char * width
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}")


def sub_separator(title):
    print(f"\n--- {title} ---")


# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────

DATA_FILE = os.path.join(PROJECT_ROOT, "data", "Lab_Session_Data.xlsx")
if not os.path.exists(DATA_FILE):
    # Fallback to original location
    DATA_FILE = os.path.join(PROJECT_ROOT, "Lab Session Data.xlsx")


def load_marketing_campaign():
    """Load and perform minimal cleaning on the marketing_campaign sheet."""
    df = pd.read_excel(DATA_FILE, sheet_name="marketing_campaign")
    # Drop rows where Income is missing (only 24 rows)
    df = df.dropna(subset=["Income"]).reset_index(drop=True)
    # Convert Dt_Customer to datetime (mixed formats present)
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=False, errors="coerce")
    return df


def load_irctc():
    """Load and clean the IRCTC Stock Price (project) dataset."""
    df = pd.read_excel(DATA_FILE, sheet_name="IRCTC Stock Price")
    # Parse Volume: e.g. '1.67M' -> 1670000, '707.73K' -> 707730
    def parse_volume(v):
        v = str(v).strip()
        if v.endswith("M"):
            return float(v[:-1]) * 1_000_000
        elif v.endswith("K"):
            return float(v[:-1]) * 1_000
        try:
            return float(v)
        except ValueError:
            return np.nan
    df["Volume_Num"] = df["Volume"].apply(parse_volume)
    df["Chg%_pct"]   = df["Chg%"] * 100   # percentage form
    return df


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A1 – Feature Type Identification (THINKING)
# ──────────────────────────────────────────────────────────────────────────────

def run_a1(df):
    separator("A1 – [THINKING] Feature Datatype Identification (marketing_campaign)")
    type_report = identify_feature_types(df)
    print(f"{'Feature':<25} {'Pandas dtype':<12} {'Scale':<10} {'#Unique':<10} {'Sample Values'}")
    print("-" * 80)
    for col, info in type_report.items():
        sample = str(info["sample_values"])[:40]
        print(f"{col:<25} {info['dtype']:<12} {info['scale']:<10} "
              f"{info['unique_count']:<10} {sample}")

    # Save to CSV
    rows = [{"Feature": k, **v} for k, v in type_report.items()]
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "a1_feature_types.csv"), index=False)
    print("\n[Saved] a1_feature_types.csv")
    return type_report


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENTS A2 & A3 – Encoding
# ──────────────────────────────────────────────────────────────────────────────

def run_a2_a3(df):
    separator("A2 & A3 – Label Encoding & One-Hot Encoding")

    categorical_cols = ["Education", "Marital_Status"]

    # ── A2: Demonstrate on a small example first ──────────────────────────────
    sub_separator("A2 – Demo: Label Encoding on 'Education' column")
    edu_vals = df["Education"].astype(str).tolist()
    le_codes, le_map, le_inv = label_encode(edu_vals)
    print(f"  Unique values     : {sorted(set(edu_vals))}")
    print(f"  Label mapping     : {le_map}")
    print(f"  First 5 encoded   : {le_codes[:5].tolist()}")

    sub_separator("A2 – Demo: One-Hot Encoding on 'Marital_Status' column")
    ms_vals = df["Marital_Status"].astype(str).tolist()
    ohe_mat, ohe_labels, _ = one_hot_encode(ms_vals)
    print(f"  Unique values     : {sorted(set(ms_vals))}")
    print(f"  OHE column names  : {ohe_labels}")
    print(f"  OHE matrix shape  : {ohe_mat.shape}")
    print(f"  First 3 rows:\n{ohe_mat[:3]}")

    # ── A3: Apply to full DataFrame ───────────────────────────────────────────
    sub_separator("A3 – Apply encodings to full dataset & study dimensionality")

    # Label encoding
    df_label, rpt_label = encode_dataframe(df, categorical_cols, encoding_type="label")
    print(f"\n  [Label Encoding]")
    print(f"    Original shape  : {rpt_label['original_shape']}")
    print(f"    Encoded shape   : {rpt_label['encoded_shape']}")
    print(f"    Columns encoded : {rpt_label['columns_encoded']}")
    print(f"    Mappings        : {rpt_label['mappings']}")

    # One-hot encoding
    df_ohe, rpt_ohe = encode_dataframe(df, categorical_cols, encoding_type="onehot")
    print(f"\n  [One-Hot Encoding]")
    print(f"    Original shape  : {rpt_ohe['original_shape']}")
    print(f"    Encoded shape   : {rpt_ohe['encoded_shape']}")
    print(f"    New columns     : {[c for c in df_ohe.columns if c not in df.columns]}")

    # Plot dimensionality comparison
    plot_dimensionality_comparison(
        df.shape,
        df_label.shape,
        df_ohe.shape,
        filename="a3_dimensionality.png"
    )
    print("\n[Plot Saved] a3_dimensionality.png")

    # Save encoded DataFrames
    df_label.to_csv(os.path.join(OUTPUT_DIR, "a3_label_encoded.csv"), index=False)
    df_ohe.to_csv(  os.path.join(OUTPUT_DIR, "a3_ohe_encoded.csv"),   index=False)
    print("[Saved] a3_label_encoded.csv  a3_ohe_encoded.csv")

    return df_label, df_ohe


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A4 – Minkowski Distance Function
# ──────────────────────────────────────────────────────────────────────────────

def run_a4():
    separator("A4 – Minkowski Distance Function (Generalized)")

    # Simple demonstration
    a = [1.0, 2.0, 3.0]
    b = [4.0, 6.0, 8.0]
    print(f"  Vector A = {a}")
    print(f"  Vector B = {b}")
    for p, name in [(1, "Manhattan"), (2, "Euclidean"), (3, "Minkowski-3")]:
        d = minkowski_distance(a, b, p=p)
        print(f"  d(A,B) for p={p} ({name:<12}) = {d:.6f}")

    return a, b


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A5 – Distance vs. p Plot (using real dataset vectors)
# ──────────────────────────────────────────────────────────────────────────────

def run_a5(df_label):
    separator("A5 – Minkowski Distance vs. p (p=1 to 10)")

    # Select two numeric feature vectors from the dataset
    numeric_cols = df_label.select_dtypes(include=[np.number]).columns.tolist()
    # Use first two customer rows (numeric features only)
    vec_a = df_label[numeric_cols].iloc[0].values.tolist()
    vec_b = df_label[numeric_cols].iloc[1].values.tolist()

    print(f"  Using first two customer feature vectors (dim={len(vec_a)})")

    p_vals, dists = distance_vs_p(vec_a, vec_b, p_max=10)

    print(f"\n  {'p':>4}   {'Distance':>12}")
    print(f"  {'-'*4}   {'-'*12}")
    for p, d in zip(p_vals, dists):
        label = "(Manhattan)" if p == 1 else ("(Euclidean)" if p == 2 else "")
        print(f"  {p:>4}   {d:>12.6f}  {label}")

    plot_distance_vs_p(p_vals, dists,
                       vec_a_label="Customer_0",
                       vec_b_label="Customer_1",
                       filename="a5_distance_vs_p.png")
    print("\n[Plot Saved] a5_distance_vs_p.png")
    return vec_a, vec_b


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A6 – Compare with scipy
# ──────────────────────────────────────────────────────────────────────────────

def run_a6(vec_a, vec_b):
    separator("A6 – Compare Custom Distance vs. scipy.spatial.distance.minkowski()")

    results = compare_with_scipy(vec_a, vec_b, p_values=[1, 2, 3, 4, 5])

    print(f"\n  {'p':>3}  {'Custom':>14}  {'SciPy':>14}  {'|Diff|':>12}  {'Match'}")
    print(f"  {'-'*3}  {'-'*14}  {'-'*14}  {'-'*12}  {'-'*5}")
    custom_vals = []
    scipy_vals  = []
    labels      = []
    for row in results:
        match_str = "[OK]" if row["match"] else "[FAIL]"
        print(f"  {row['p']:>3}  {row['custom']:>14.8f}  {row['scipy']:>14.8f}"
              f"  {row['diff']:>12.2e}  {match_str}")
        custom_vals.append(row["custom"])
        scipy_vals.append(row["scipy"])
        labels.append(f"p={row['p']}")

    plot_comparison_bar(labels, custom_vals, scipy_vals,
                        title="A6: Custom Minkowski vs. SciPy",
                        y_label="Distance",
                        filename="a6_distance_comparison.png")
    print("\n[Plot Saved] a6_distance_comparison.png")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A7 – Dot Product & Euclidean Norm
# ──────────────────────────────────────────────────────────────────────────────

def run_a7():
    separator("A7 – Dot Product & Euclidean Norm vs. NumPy")

    # Use simple illustrative vectors
    a = [3.0, 1.0, 4.0, 1.0, 5.0]
    b = [9.0, 2.0, 6.0, 5.0, 3.0]

    print(f"  A = {a}")
    print(f"  B = {b}")

    sub_separator("Dot Product")
    dp = dot_product(a, b)
    print(f"  Custom  A·B  = {dp:.6f}")

    sub_separator("Euclidean Norm")
    norm_a = euclidean_norm(a)
    norm_b = euclidean_norm(b)
    print(f"  Custom ||A|| = {norm_a:.6f}")
    print(f"  Custom ||B|| = {norm_b:.6f}")

    sub_separator("Compare with NumPy")
    report = dnp(a, b)
    print(f"  Dot Product   : custom={report['dot_custom']:.6f}, "
          f"numpy={report['dot_numpy']:.6f}, match={report['dot_match']}")
    print(f"  ||A||         : custom={report['norm_a_custom']:.6f}, "
          f"numpy={report['norm_a_numpy']:.6f}, match={report['norm_a_match']}")
    print(f"  ||B||         : custom={report['norm_b_custom']:.6f}, "
          f"numpy={report['norm_b_numpy']:.6f}, match={report['norm_b_match']}")

    # Plot comparison
    labels = ["Dot Product", "Norm A", "Norm B"]
    custom = [report["dot_custom"],  report["norm_a_custom"],  report["norm_b_custom"]]
    numpy_ = [report["dot_numpy"],   report["norm_a_numpy"],   report["norm_b_numpy"]]
    plot_comparison_bar(labels, custom, numpy_,
                        title="A7: Custom Dot/Norm vs. NumPy",
                        y_label="Value",
                        filename="a7_dot_norm_comparison.png")
    print("\n[Plot Saved] a7_dot_norm_comparison.png")
    return report


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A8 – Custom Statistics
# ──────────────────────────────────────────────────────────────────────────────

def run_a8(df_label):
    separator("A8 – Custom Mean, Variance & Standard Deviation (column-wise)")

    # Select numeric columns only
    numeric_df = df_label.select_dtypes(include=[np.number])
    numeric_mat = numeric_df.values.astype(float)
    feature_names = numeric_df.columns.tolist()

    stats = dataset_statistics(numeric_mat, feature_names)

    print(f"\n  {'Feature':<25} {'Mean':>12} {'Variance':>14} {'Std Dev':>12}")
    print(f"  {'-'*25} {'-'*12} {'-'*14} {'-'*12}")
    for feat, s in stats.items():
        print(f"  {feat:<25} {s['mean']:>12.4f} {s['variance']:>14.4f} {s['std_dev']:>12.4f}")

    # Save statistics
    rows = [{"Feature": k, **v} for k, v in stats.items()]
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "a8_statistics.csv"), index=False)
    print("\n[Saved] a8_statistics.csv")
    return stats, numeric_mat, feature_names


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A9 – Compare with NumPy
# ──────────────────────────────────────────────────────────────────────────────

def run_a9(numeric_mat, feature_names):
    separator("A9 – Compare Custom Statistics vs. NumPy (mean & std)")

    comparison = snp(numeric_mat, feature_names)

    print(f"\n  {'Feature':<25} {'Mean(C)':>10} {'Mean(N)':>10} {'M_ok':>5} "
          f"{'Std(C)':>10} {'Std(N)':>10} {'S_ok':>5}")
    print(f"  {'-'*80}")

    all_mean_ok = True
    all_std_ok  = True
    for feat, c in comparison.items():
        m_ok = "[OK]" if c["mean_match"] else "[FAIL]"
        s_ok = "[OK]" if c["std_match"]  else "[FAIL]"
        if not c["mean_match"]: all_mean_ok = False
        if not c["std_match"]:  all_std_ok  = False
        print(f"  {feat:<25} {c['mean_custom']:>10.4f} {c['mean_numpy']:>10.4f} "
              f"{m_ok:>5} {c['std_custom']:>10.4f} {c['std_numpy']:>10.4f} {s_ok:>5}")

    print(f"\n  All means match: {all_mean_ok}")
    print(f"  All stds  match: {all_std_ok}")

    # Plot top 10 features mean comparison
    top_features  = list(comparison.keys())[:10]
    custom_means  = [comparison[f]["mean_custom"] for f in top_features]
    numpy_means   = [comparison[f]["mean_numpy"]  for f in top_features]
    plot_comparison_bar(top_features, custom_means, numpy_means,
                        title="A9: Custom Mean vs. NumPy Mean (top 10 features)",
                        y_label="Mean Value",
                        filename="a9_mean_comparison.png")
    print("\n[Plot Saved] a9_mean_comparison.png")
    return comparison


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A10 – Histogram
# ──────────────────────────────────────────────────────────────────────────────

def run_a10(df):
    separator("A10 – Histogram Analysis: 'Income' Feature")

    feature   = "Income"
    values    = df[feature].dropna().values

    hist_data = histogram_analysis(values, n_bins=20, feature_name=feature)

    print(f"\n  Feature     : {feature}")
    print(f"  Samples     : {hist_data['n_samples']}")
    print(f"  Bins        : {hist_data['n_bins']}")
    print(f"  Mean        : {hist_data['mean']:.2f}")
    print(f"  Variance    : {hist_data['variance']:.2f}")
    print(f"  Std Dev     : {hist_data['std_dev']:.2f}")
    print(f"\n  {'Bin Range':<25} {'Count':>8}")
    print(f"  {'-'*35}")
    for i, (left_edge, count) in enumerate(zip(hist_data["bins"], hist_data["counts"])):
        right_edge = hist_data["bin_edges"][i + 1]
        print(f"  [{left_edge:>10.2f} – {right_edge:>10.2f}) : {count:>5}")

    plot_histogram(hist_data, filename="a10_income_histogram.png")
    print("\n[Plot Saved] a10_income_histogram.png")
    return hist_data


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT A11 – K-Means Clustering
# ──────────────────────────────────────────────────────────────────────────────

def run_a11(df_label, k=4):
    separator(f"A11 – K-Means Clustering (k={k}) on marketing_campaign")

    # Prepare numeric matrix; fill NaN with column mean for clustering
    numeric_cols = ["Income", "MntWines", "MntFruits", "MntMeatProducts",
                    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
                    "NumDealsPurchases", "NumWebPurchases",
                    "NumCatalogPurchases", "NumStorePurchases",
                    "NumWebVisitsMonth", "Recency"]

    mat = df_label[numeric_cols].copy().fillna(df_label[numeric_cols].mean())

    # Normalise (z-score) to make features comparable
    mat_arr = mat.values.astype(float)
    col_means = mat_arr.mean(axis=0)
    col_stds  = mat_arr.std(axis=0)
    col_stds[col_stds == 0] = 1.0   # avoid division by zero
    mat_norm = (mat_arr - col_means) / col_stds

    sub_separator("Running K-Means (k-means++ initialisation, max_iter=300)")
    result = kmeans(mat_norm, k=k, max_iterations=300,
                    init_method="kmeans++", random_seed=42)

    print(f"  Converged       : {result['converged']}")
    print(f"  Iterations      : {result['n_iterations']}")
    print(f"  Final Inertia   : {result['inertia']:.4f}")
    print(f"  Cluster sizes   : {result['cluster_sizes']}")

    # Add cluster labels to the DataFrame for inspection
    df_clustered = df_label.copy()
    df_clustered["Cluster"] = result["labels"]

    # ── Elbow Method ──────────────────────────────────────────────────────────
    sub_separator("Elbow Method (k=2 to 10)")
    k_vals, inertias = elbow_method(mat_norm, k_range=range(2, 11), random_seed=42)
    print(f"\n  {'k':>4}  {'Inertia':>14}")
    print(f"  {'-'*20}")
    for k_v, inert in zip(k_vals, inertias):
        print(f"  {k_v:>4}  {inert:>14.4f}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_cluster_scatter(
        mat_norm, result["labels"], result["centroids"],
        feature_names=numeric_cols,
        feat_x=0,  # Income
        feat_y=1,  # MntWines
        title=f"K-Means Clusters (k={k}): Income vs MntWines",
        filename="a11_kmeans_scatter.png"
    )
    plot_elbow_curve(k_vals, inertias, optimal_k=k,
                     filename="a11_elbow_curve.png")
    plot_centroid_convergence(result["history"],
                              filename="a11_convergence.png")

    print("\n[Plots Saved] a11_kmeans_scatter.png | a11_elbow_curve.png | a11_convergence.png")

    # Save results
    df_clustered.to_csv(
        os.path.join(OUTPUT_DIR, "a11_clustered_data.csv"), index=False)
    print("[Saved] a11_clustered_data.csv")
    return result, df_clustered


# ──────────────────────────────────────────────────────────────────────────────
# PROJECT DATASET: IRCTC Stock Price (A2–A11 replicated)
# ──────────────────────────────────────────────────────────────────────────────

def run_project_dataset(df_irctc):
    separator("PROJECT DATASET – IRCTC Stock Price (Repeat A2–A11)")

    # ── Feature types ─────────────────────────────────────────────────────────
    sub_separator("Feature Type Identification")
    type_report = identify_feature_types(df_irctc)
    for col, info in type_report.items():
        print(f"  {col:<15} {info['scale']:<10} dtype={info['dtype']}")

    # ── Encoding on 'Month' and 'Day' ────────────────────────────────────────
    sub_separator("Label Encoding: Month, Day")
    cat_cols = ["Month", "Day"]
    df_irctc_le, rpt_le = encode_dataframe(df_irctc[cat_cols + ["Price","Open","High","Low","Volume_Num","Chg%_pct"]],
                                            cat_cols, encoding_type="label")
    print(f"  After label encoding: {rpt_le['encoded_shape']}")
    print(f"  Mappings: {rpt_le['mappings']}")

    df_irctc_ohe, rpt_ohe = encode_dataframe(df_irctc[cat_cols + ["Price","Open","High","Low","Volume_Num","Chg%_pct"]],
                                              cat_cols, encoding_type="onehot")
    print(f"  After one-hot encoding: {rpt_ohe['encoded_shape']}")

    # ── Statistics on numeric features ───────────────────────────────────────
    sub_separator("Statistics (Price, Open, High, Low)")
    numeric_irctc_cols = ["Price", "Open", "High", "Low", "Volume_Num", "Chg%_pct"]
    irctc_mat = df_irctc[numeric_irctc_cols].dropna().values.astype(float)
    stats = dataset_statistics(irctc_mat, numeric_irctc_cols)
    print(f"\n  {'Feature':<15} {'Mean':>12} {'Std Dev':>12}")
    print(f"  {'-'*40}")
    for feat, s in stats.items():
        print(f"  {feat:<15} {s['mean']:>12.4f} {s['std_dev']:>12.4f}")

    # ── Histogram on 'Price' ──────────────────────────────────────────────────
    sub_separator("Histogram: IRCTC Price")
    price_hist = histogram_analysis(df_irctc["Price"].dropna().values,
                                    n_bins=15, feature_name="IRCTC Price")
    plot_histogram(price_hist, filename="proj_irctc_price_histogram.png")
    print(f"  Mean={price_hist['mean']:.2f}  Std={price_hist['std_dev']:.2f}")
    print("[Plot Saved] proj_irctc_price_histogram.png")

    # ── Distance between two stock records ───────────────────────────────────
    sub_separator("Minkowski Distance between two IRCTC records")
    numeric_irctc = df_irctc[["Price", "Open", "High", "Low"]].dropna().values
    vec_a = numeric_irctc[0].tolist()
    vec_b = numeric_irctc[1].tolist()
    p_vals_i, dists_i = distance_vs_p(vec_a, vec_b, p_max=10)
    plot_distance_vs_p(p_vals_i, dists_i,
                       vec_a_label="Day0", vec_b_label="Day1",
                       filename="proj_irctc_distance_vs_p.png")
    print("[Plot Saved] proj_irctc_distance_vs_p.png")

    # ── K-Means on IRCTC ─────────────────────────────────────────────────────
    sub_separator("K-Means Clustering on IRCTC (k=3)")
    irctc_norm = (irctc_mat - irctc_mat.mean(axis=0)) / (irctc_mat.std(axis=0) + 1e-10)
    irctc_result = kmeans(irctc_norm, k=3, max_iterations=300, random_seed=42)
    print(f"  Converged: {irctc_result['converged']}  |  Iterations: {irctc_result['n_iterations']}")
    print(f"  Inertia  : {irctc_result['inertia']:.4f}")
    print(f"  Cluster sizes: {irctc_result['cluster_sizes']}")

    plot_cluster_scatter(
        irctc_norm, irctc_result["labels"], irctc_result["centroids"],
        feature_names=numeric_irctc_cols,
        feat_x=0, feat_y=1,
        title="IRCTC K-Means Clusters (k=3): Price vs Open",
        filename="proj_irctc_kmeans_scatter.png"
    )
    k_vals_i, iner_i = elbow_method(irctc_norm, k_range=range(2, 8), random_seed=42)
    plot_elbow_curve(k_vals_i, iner_i, filename="proj_irctc_elbow.png")
    print("[Plots Saved] proj_irctc_kmeans_scatter.png | proj_irctc_elbow.png")
    return irctc_result


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  23CSE301 | Lab Session 03 | Data Mining Lab")
    print("  Encoding · Distance · Statistics · K-Means Clustering")
    print("=" * 70)

    # ── Load Data ─────────────────────────────────────────────────────────────
    print("\nLoading datasets …")
    df_mc    = load_marketing_campaign()
    df_irctc = load_irctc()
    print(f"  marketing_campaign: {df_mc.shape}")
    print(f"  IRCTC Stock Price : {df_irctc.shape}")

    # ── Copy data file to data/ folder for portability ───────────────────────
    import shutil
    src = os.path.join(PROJECT_ROOT, "Lab Session Data.xlsx")
    dst = os.path.join(PROJECT_ROOT, "data", "Lab_Session_Data.xlsx")
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy2(src, dst)

    # ══ MARKETING CAMPAIGN EXPERIMENTS ══════════════════════════════════════

    # A1 – Feature type identification
    run_a1(df_mc)

    # A2 & A3 – Encoding
    df_label, df_ohe = run_a2_a3(df_mc)

    # A4 – Minkowski distance demo
    vec_a_demo, vec_b_demo = run_a4()

    # A5 – Distance vs. p using real dataset vectors
    vec_a_real, vec_b_real = run_a5(df_label)

    # A6 – Compare with scipy
    run_a6(vec_a_real, vec_b_real)

    # A7 – Dot product & Euclidean norm
    run_a7()

    # A8 – Custom statistics
    stats, numeric_mat, feature_names = run_a8(df_label)

    # A9 – Compare with numpy
    run_a9(numeric_mat, feature_names)

    # A10 – Histogram
    run_a10(df_mc)

    # A11 – K-Means
    run_a11(df_label, k=4)

    # ══ PROJECT DATASET (IRCTC) ══════════════════════════════════════════════
    run_project_dataset(df_irctc)

    # ── Summary ───────────────────────────────────────────────────────────────
    separator("DONE – Summary of Outputs", char="*")
    print(f"\n  Plots  -> {RESULTS_DIR}")
    print(f"  CSVs   -> {OUTPUT_DIR}")
    print(f"\n  All {10} experiments (A1–A11 + project dataset) completed successfully.")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
