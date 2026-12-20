"""
Chunked streaming dataset ingestion and validation for CICIoT2023 and Edge-IIoTset.
Prevents memory exhaustion by reading in manageable batches.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from twincred.datasets.schema import DatasetSchema
from twincred.utils.errors import ErrorCode, TwinCredError


def inspect_csv_schema(file_path: Path, max_rows: int = 100) -> Tuple[List[str], Dict[str, str]]:
    """Reads first few rows of CSV to inspect available column names and datatypes."""
    df_sample = pd.read_csv(file_path, nrows=max_rows)
    cols = list(df_sample.columns)
    dtypes = {c: str(df_sample[c].dtype) for c in cols}
    return cols, dtypes


def load_and_validate_tabular_data(
    file_path: Path,
    schema: DatasetSchema,
    label_map: Dict[str, int],
    chunk_size: int = 50000,
    max_total_rows: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Loads raw CSV in chunks, drops excluded/target columns, handles non-finite values,
    maps target labels to integer IDs, and returns (features, labels, feature_names).
    If max_total_rows is specified, applies deterministic class-stratified reservoir sampling
    across the entire source file rather than a biased prefix slice.
    """
    rng = np.random.default_rng(seed)
    feature_names = []

    # Inspect header to identify valid columns and avoid parsing excluded/binary payload columns
    header_df = pd.read_csv(file_path, nrows=0)
    stripped_to_orig = {c.strip(): c for c in header_df.columns}
    if schema.target_column not in stripped_to_orig:
        raise TwinCredError(
            f"Target column '{schema.target_column}' missing from {file_path.name}",
            code=ErrorCode.SCHEMA_VIOLATION,
        )
    usecols = [
        orig for stripped, orig in stripped_to_orig.items()
        if stripped not in schema.excluded_columns or stripped == schema.target_column
    ]

    if max_total_rows is None:
        feature_chunks = []
        label_chunks = []
        for chunk in pd.read_csv(file_path, chunksize=chunk_size, usecols=usecols, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            if schema.target_column not in chunk.columns:
                raise TwinCredError(
                    f"Target column '{schema.target_column}' missing from {file_path.name}",
                    code=ErrorCode.SCHEMA_VIOLATION,
                )
            raw_labels = chunk[schema.target_column].astype(str).str.strip()
            unknown = set(raw_labels.unique()) - set(label_map.keys())
            if unknown:
                raise TwinCredError(
                    f"Unknown labels encountered in {file_path.name}: {unknown}",
                    code=ErrorCode.UNKNOWN_LABEL,
                )
            mapped_labels = raw_labels.map(label_map).to_numpy(dtype=np.int64)
            feature_cols = [c for c in chunk.columns if c not in schema.excluded_columns and c != schema.target_column]
            if not feature_names:
                feature_names = feature_cols

            df_feat = chunk[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            df_feat = df_feat.replace([np.inf, -np.inf], 0.0)
            arr64 = np.nan_to_num(df_feat.to_numpy(dtype=np.float64), nan=0.0, posinf=1e12, neginf=-1e12)
            arr64 = np.clip(arr64, -1e12, 1e12)
            feat_arr = np.nan_to_num(arr64.astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)

            feature_chunks.append(feat_arr)
            label_chunks.append(mapped_labels)

        features = np.vstack(feature_chunks)
        labels = np.concatenate(label_chunks)
        return features, labels, feature_names

    # Deterministic Class-Stratified Reservoir Sampling across the entire file
    unique_classes = sorted(list(set(label_map.values())))
    num_classes = len(unique_classes)
    quota_per_class = max(1, max_total_rows // num_classes)

    class_reservoirs: Dict[int, List[np.ndarray]] = {c: [] for c in unique_classes}
    class_seen: Dict[int, int] = {c: 0 for c in unique_classes}

    for chunk in pd.read_csv(file_path, chunksize=chunk_size, usecols=usecols, low_memory=False):
        chunk.columns = chunk.columns.str.strip()
        if schema.target_column not in chunk.columns:
            raise TwinCredError(
                f"Target column '{schema.target_column}' missing from {file_path.name}",
                code=ErrorCode.SCHEMA_VIOLATION,
            )
        raw_labels = chunk[schema.target_column].astype(str).str.strip()
        unknown = set(raw_labels.unique()) - set(label_map.keys())
        if unknown:
            raise TwinCredError(
                f"Unknown labels encountered in {file_path.name}: {unknown}",
                code=ErrorCode.UNKNOWN_LABEL,
            )
        mapped_labels = raw_labels.map(label_map).to_numpy(dtype=np.int64)
        feature_cols = [c for c in chunk.columns if c not in schema.excluded_columns and c != schema.target_column]
        if not feature_names:
            feature_names = feature_cols

        df_feat = chunk[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        df_feat = df_feat.replace([np.inf, -np.inf], 0.0)
        arr64 = np.nan_to_num(df_feat.to_numpy(dtype=np.float64), nan=0.0, posinf=1e12, neginf=-1e12)
        arr64 = np.clip(arr64, -1e12, 1e12)
        feat_arr = np.nan_to_num(arr64.astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)

        # Update per-class reservoirs
        for row_idx in range(len(mapped_labels)):
            c = int(mapped_labels[row_idx])
            class_seen[c] += 1
            if len(class_reservoirs[c]) < quota_per_class:
                class_reservoirs[c].append(feat_arr[row_idx])
            else:
                j = int(rng.integers(0, class_seen[c]))
                if j < quota_per_class:
                    class_reservoirs[c][j] = feat_arr[row_idx]

    all_feats = []
    all_labels = []
    for c in unique_classes:
        res = class_reservoirs[c]
        if res:
            all_feats.append(np.array(res, dtype=np.float32))
            all_labels.append(np.full(len(res), c, dtype=np.int64))

    features = np.vstack(all_feats)
    labels = np.concatenate(all_labels)

    # Deterministic shuffle to mix classes
    perm = rng.permutation(len(labels))
    features = features[perm]
    labels = labels[perm]

    return features, labels, feature_names
