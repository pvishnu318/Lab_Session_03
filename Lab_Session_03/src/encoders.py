"""
encoders.py
===========
Module: Categorical Feature Encoding
Lab Session 03 | 23CSE301

Implements:
    A2 - label_encode()    : Converts categorical labels to integer indices.
    A2 - one_hot_encode()  : Converts categorical labels to binary (0/1) indicator columns.
    A3 - encode_dataframe(): Applies both encodings to a full DataFrame, returns encoded
                             DataFrame and a dimensionality report.

Reference:
    Class notes on Feature Engineering / Encoding.
"""

import numpy as np


# ---------------------------------------------------------------------------
# A2 – Label Encoding
# ---------------------------------------------------------------------------

def label_encode(values):
    """
    Perform Label Encoding on a list / array of categorical values.

    Label Encoding assigns a unique integer (0, 1, 2, …) to each unique
    category in alphabetical (sorted) order.

    Parameters
    ----------
    values : list or array-like
        A 1-D collection of categorical values (strings, integers, etc.).

    Returns
    -------
    encoded : numpy.ndarray of int
        Integer-encoded array (same length as `values`).
    mapping : dict
        Dictionary mapping {original_label -> integer_code}.
    inverse_mapping : dict
        Dictionary mapping {integer_code -> original_label}.

    Examples
    --------
    >>> encoded, fwd, inv = label_encode(['cat', 'dog', 'cat', 'bird'])
    >>> encoded
    array([1, 2, 1, 0])
    >>> fwd
    {'bird': 0, 'cat': 1, 'dog': 2}
    """
    # Collect unique categories in sorted order for reproducibility
    unique_labels = sorted(set(values), key=lambda x: str(x))

    # Build forward and inverse mappings
    mapping         = {label: idx for idx, label in enumerate(unique_labels)}
    inverse_mapping = {idx: label for label, idx in mapping.items()}

    # Map every element to its integer code
    encoded = np.array([mapping[v] for v in values], dtype=int)

    return encoded, mapping, inverse_mapping


# ---------------------------------------------------------------------------
# A2 – One-Hot Encoding
# ---------------------------------------------------------------------------

def one_hot_encode(values):
    """
    Perform One-Hot Encoding on a list / array of categorical values.

    One-Hot Encoding creates one binary column per unique category.
    The column corresponding to the active category is set to 1; all
    others remain 0.  This avoids imposing an ordinal relationship between
    categories.

    Parameters
    ----------
    values : list or array-like
        A 1-D collection of categorical values.

    Returns
    -------
    ohe_matrix : numpy.ndarray of int, shape (n_samples, n_categories)
        Binary indicator matrix.
    column_names : list of str
        Column header for each binary indicator column, formatted as
        ``"<original_feature>_<category>"``.
    unique_labels : list
        Sorted list of unique categories used during encoding.

    Examples
    --------
    >>> matrix, cols, cats = one_hot_encode(['cat', 'dog', 'cat', 'bird'])
    >>> matrix
    array([[0, 1, 0],
           [0, 0, 1],
           [0, 1, 0],
           [1, 0, 0]])
    >>> cols
    ['bird', 'cat', 'dog']
    """
    # Sorted unique categories → one column per category
    unique_labels = sorted(set(values), key=lambda x: str(x))
    n_samples     = len(values)
    n_categories  = len(unique_labels)

    # Initialise binary matrix with zeros
    ohe_matrix = np.zeros((n_samples, n_categories), dtype=int)

    # Set the appropriate column to 1 for each sample
    label_to_col = {label: idx for idx, label in enumerate(unique_labels)}
    for row_idx, val in enumerate(values):
        ohe_matrix[row_idx, label_to_col[val]] = 1

    return ohe_matrix, unique_labels, unique_labels


# ---------------------------------------------------------------------------
# A3 – Apply Encoding to a DataFrame
# ---------------------------------------------------------------------------

def encode_dataframe(df, categorical_cols=None, encoding_type="label"):
    """
    Apply Label Encoding or One-Hot Encoding to categorical columns
    of a pandas DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame (may contain mixed numeric + categorical columns).
    categorical_cols : list of str, optional
        Column names to encode.  If ``None``, all object-dtype columns are
        detected automatically.
    encoding_type : {"label", "onehot"}
        Which encoding strategy to apply.
        - "label"  → replaces categorical column with a single integer column.
        - "onehot" → replaces categorical column with multiple binary columns.

    Returns
    -------
    encoded_df : pandas.DataFrame
        Transformed DataFrame.
    report : dict
        Dictionary with keys:
          "original_shape"  : (rows, cols) before encoding.
          "encoded_shape"   : (rows, cols) after  encoding.
          "columns_encoded" : list of column names that were transformed.
          "mappings"        : {col: {label: code}} (label mode only).

    Raises
    ------
    ValueError
        If `encoding_type` is not "label" or "onehot".
    """
    import pandas as pd

    if encoding_type not in ("label", "onehot"):
        raise ValueError(f"encoding_type must be 'label' or 'onehot', got '{encoding_type}'.")

    # Auto-detect categorical columns if not specified
    if categorical_cols is None:
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # Work on a copy to avoid mutating the original DataFrame
    encoded_df = df.copy()
    mappings   = {}
    original_shape = df.shape

    for col in categorical_cols:
        values = df[col].astype(str).tolist()

        if encoding_type == "label":
            # Label Encoding: replace column values with integer codes
            encoded, fwd_map, _ = label_encode(values)
            encoded_df[col]     = encoded
            mappings[col]       = fwd_map

        else:  # one-hot
            # One-Hot Encoding: remove original column, add binary columns
            ohe_matrix, col_labels, _ = one_hot_encode(values)
            ohe_col_names = [f"{col}_{lbl}" for lbl in col_labels]

            # Drop original categorical column
            encoded_df = encoded_df.drop(columns=[col])

            # Insert new binary columns at the same position
            for i, new_col in enumerate(ohe_col_names):
                encoded_df[new_col] = ohe_matrix[:, i]

    report = {
        "original_shape" : original_shape,
        "encoded_shape"  : encoded_df.shape,
        "columns_encoded": categorical_cols,
        "mappings"       : mappings if encoding_type == "label" else "N/A (one-hot mode)",
    }

    return encoded_df, report


# ---------------------------------------------------------------------------
# Helper – Identify feature data types
# ---------------------------------------------------------------------------

def identify_feature_types(df):
    """
    A1 – [THINKING] Classify each column of a DataFrame according to the
    measurement scale commonly used in statistics & data mining:

        Nominal  – Categories with no inherent order (e.g., Gender, Education).
        Ordinal  – Categories with a meaningful order (e.g., Low < Medium < High).
        Interval – Numeric with equal intervals but no absolute zero (e.g., Year, ID).
        Ratio    – Numeric with equal intervals AND a true zero (e.g., Income, Age).

    This is a heuristic helper; human domain knowledge should always be
    applied to confirm the classification.

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    type_report : dict
        {column_name: {"dtype": ..., "scale": "Nominal|Ordinal|Interval|Ratio",
                        "unique_count": int, "sample_values": list}}
    """
    import pandas as pd

    # Known ordinal patterns in the marketing_campaign dataset
    ORDINAL_KEYWORDS = {"education", "level", "grade", "rating", "rank",
                        "stage", "class", "tier", "priority", "order"}

    # Columns whose name pattern suggests Interval scale (no true zero)
    INTERVAL_KEYWORDS = {"year", "id", "dt_", "date", "month", "day"}

    type_report = {}

    for col in df.columns:
        col_lower    = col.lower()
        col_dtype    = df[col].dtype
        n_unique     = df[col].nunique()
        sample_vals  = df[col].dropna().unique()[:5].tolist()

        # Determine measurement scale
        # Determine if column is string/categorical using pandas api (compatible with new StringDtype)
        is_string_like = (
            col_dtype == "object"
            or col_dtype.name == "category"
            or col_dtype.name == "string"
            or str(col_dtype).startswith("String")
            or str(col_dtype) == "str"
        )

        if is_string_like:
            # String / categorical column
            # Check if any ordinal keyword appears in the column name
            if any(kw in col_lower for kw in ORDINAL_KEYWORDS):
                scale = "Ordinal"
            else:
                scale = "Nominal"

        else:
            # Try numeric type check safely (avoids TypeError on extension dtypes)
            try:
                is_int   = np.issubdtype(col_dtype, np.integer)
                is_float = np.issubdtype(col_dtype, np.floating)
            except TypeError:
                is_int = is_float = False

            if is_int or is_float:
                # Numeric column — distinguish Interval vs Ratio by checking for true-zero
                if any(kw in col_lower for kw in INTERVAL_KEYWORDS):
                    scale = "Interval"
                else:
                    try:
                        min_val = df[col].min()
                        scale = "Ratio" if min_val >= 0 else "Interval"
                    except Exception:
                        scale = "Ratio"
            else:
                scale = "Unknown"

        type_report[col] = {
            "dtype"       : str(col_dtype),
            "scale"       : scale,
            "unique_count": n_unique,
            "sample_values": sample_vals,
        }

    return type_report
