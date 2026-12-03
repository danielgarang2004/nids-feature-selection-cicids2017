# Command-line parsing, used for the optional --include-friday switch.
import argparse
# SHA-256 fingerprints let the audit log prove which raw file version was cleaned.
import hashlib
# JSON is used to save the audit logs and the constant-column list.
import json

# NumPy is used here to count infinite values.
import numpy as np
# pandas does the CSV reading and all table cleaning.
import pandas as pd

# Shared folder paths and settings (excluded columns etc.) live in config.py.
import config


# Helper that returns the SHA-256 fingerprint of a file.
def sha256(path):
    # Create an empty hash object that will be fed the file contents.
    digest = hashlib.sha256()
    # Open the file in binary mode so bytes are hashed exactly as stored.
    with path.open("rb") as handle:
        # Read 1 MiB at a time until an empty read (b"") so large CSVs are never loaded fully into memory.
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            # Add this block of bytes to the running hash.
            digest.update(block)
    # Return the final fingerprint as a hexadecimal string.
    return digest.hexdigest()


# Clean one raw CICIDS2017 CSV; constant_columns=None means "work them out from this file" (done for Wednesday), otherwise reuse the given list.
def clean_one(path, constant_columns=None):
    # Read the raw CSV; low_memory=False stops pandas guessing column types chunk by chunk.
    raw = pd.read_csv(path, low_memory=False)
    # Raw CICIDS2017 headers contain stray spaces, so strip them from every column name.
    raw.columns = [str(c).strip() for c in raw.columns]
    # Safety check: the target column must exist.
    if "Label" not in raw.columns:
        # Stop with a clear error if Label is missing, rather than failing later.
        raise ValueError(f"{path.name}: Label column is missing")

    # Record the raw shape for the audit log.
    original_rows, original_columns = raw.shape
    # Find which configured duplicate columns (e.g. Fwd Header Length.1) are actually present in this file.
    duplicate_columns_removed = [
        c for c in config.DUPLICATE_COLUMNS
        if c in raw.columns and c != "Label"
    ]
    # Drop the duplicated columns so the same feature is not counted twice.
    raw = raw.drop(columns=duplicate_columns_removed)

    # Turn the Label column into clean strings without stray whitespace.
    labels = raw["Label"].astype(str).str.strip()
    # Make a binary target: 0 = BENIGN, 1 = any attack (case-insensitive comparison).
    y = (labels.str.upper() != "BENIGN").astype("int8")
    # All remaining columns except Label are candidate features.
    feature_columns = [c for c in raw.columns if c != "Label"]
    # Force every feature to numeric; anything that cannot be parsed becomes NaN.
    X = raw[feature_columns].apply(pd.to_numeric, errors="coerce")
    # Count infinite values (e.g. from rate features) for the audit log before they are removed.
    inf_count = int(np.isinf(X.to_numpy(dtype="float64", copy=False)).sum())
    # Convert +/- infinity to NaN so they are treated like other invalid values.
    X = X.replace([np.inf, -np.inf], np.nan)
    # Flag every row that has at least one NaN feature.
    invalid_mask = X.isna().any(axis=1)
    # Count the invalid rows for the audit log.
    invalid_rows = int(invalid_mask.sum())
    # Drop the invalid rows from the features and renumber the index from 0.
    X = X.loc[~invalid_mask].reset_index(drop=True)
    # Drop the same rows from the target so features and labels stay aligned.
    y = y.loc[~invalid_mask].reset_index(drop=True)

    # Detect feature vectors carrying both labels before removing the label
    # and Destination Port. Ambiguous vectors are excluded rather than given
    # an arbitrary target.
    # Hash each row's feature vector (64-bit) so identical flows can be found cheaply without comparing every column.
    feature_hash = pd.util.hash_pandas_object(X, index=False).astype("uint64")
    # Count how many distinct labels each feature-vector hash has; this finds identical vectors labelled both benign and attack.
    label_counts = pd.DataFrame({"hash": feature_hash, "target": y}).groupby(
        "hash"
    )["target"].nunique()
    # Collect the hashes whose identical feature vectors carry both labels.
    conflict_hashes = set(label_counts[label_counts > 1].index.tolist())
    # Mark every row whose feature vector belongs to a conflicting hash.
    conflict_mask = feature_hash.isin(conflict_hashes)
    # Count the conflicting rows for the audit log.
    conflicting_rows = int(conflict_mask.sum())
    # Remove the label-conflicting rows from the features (they have no trustworthy target).
    X = X.loc[~conflict_mask].reset_index(drop=True)
    # Remove the same rows from the target.
    y = y.loc[~conflict_mask].reset_index(drop=True)
    # Remove the same rows from the hash series so it stays aligned with X and y.
    feature_hash = feature_hash.loc[~conflict_mask].reset_index(drop=True)

    # Mark second and later copies of identical feature vectors, keeping the first, to avoid duplicate leakage between train and test.
    duplicate_mask = feature_hash.duplicated(keep="first")
    # Count the duplicates for the audit log.
    duplicate_rows = int(duplicate_mask.sum())
    # Drop the duplicate rows from the features.
    X = X.loc[~duplicate_mask].reset_index(drop=True)
    # Drop the same rows from the target.
    y = y.loc[~duplicate_mask].reset_index(drop=True)

    # Only the first call (Wednesday) works out the constant columns; later calls reuse that list.
    if constant_columns is None:
        # Take the features without the excluded columns, so constants are judged on columns that will actually be kept.
        candidate = X.drop(
            columns=[c for c in config.EXCLUDE_COLUMNS if c in X.columns]
        )
        # List columns with one value or fewer (NaN counted as a value), which carry no information.
        constant_columns = [
            c for c in candidate.columns if candidate[c].nunique(dropna=False) <= 1
        ]

    # Copy the features so the original X is not modified when the target is added.
    output = X.copy()
    # Attach the binary target as the last column called "target".
    output["target"] = y.to_numpy()
    # Remove excluded columns (Destination Port, Label) and the constant columns; errors="ignore" skips any that are absent.
    output = output.drop(
        columns=[c for c in config.EXCLUDE_COLUMNS if c in output.columns]
        + [c for c in constant_columns if c in output.columns],
        errors="ignore",
    )

    # Return the cleaned table and a dictionary describing every cleaning step for the audit trail.
    return output, {
        "file": path.name,
        "sha256": sha256(path),
        "original_rows": int(original_rows),
        "original_columns": int(original_columns),
        "duplicate_columns_removed": duplicate_columns_removed,
        "infinite_values": inf_count,
        "invalid_rows_removed": invalid_rows,
        "conflicting_label_rows_removed": conflicting_rows,
        "exact_duplicate_rows_removed": duplicate_rows,
        "final_rows": int(len(output)),
        "final_features": int(output.shape[1] - 1),
        "benign_rows": int((output["target"] == 0).sum()),
        "malicious_rows": int((output["target"] == 1).sum()),
        "constant_columns": list(constant_columns),
    }


# Entry point: clean Wednesday, and optionally the Friday files.
def main():
    # Create the command-line parser.
    parser = argparse.ArgumentParser()
    # Register the optional --include-friday flag (off unless given).
    parser.add_argument(
        "--include-friday",
        action="store_true",
        help="Clean Friday files using the Wednesday-derived feature policy.",
    )
    # Read the command-line arguments.
    args = parser.parse_args()

    # Build the full path of the raw Wednesday file.
    wed_path = config.RAW_DIR / config.WEDNESDAY_FILE
    # Check the raw file exists.
    if not wed_path.exists():
        # Stop with a clear message if the raw data have not been downloaded.
        raise FileNotFoundError(f"Missing raw file: {wed_path}")

    # Clean Wednesday; this also decides which constant columns are dropped.
    wed, wed_log = clean_one(wed_path)
    # Take the Wednesday constant-column list out of its audit log.
    constant_columns = wed_log["constant_columns"]
    # Save that list so every later step uses exactly the same feature policy.
    config.CONSTANT_COLUMNS_FILE.write_text(json.dumps(constant_columns, indent=2))
    # Save the cleaned Wednesday table as parquet without the row index.
    wed.to_parquet(config.PROCESSED_DIR / "Wednesday_clean.parquet", index=False)

    # Start the list of audit logs with the Wednesday log.
    logs = [wed_log]
    # Only clean the Friday files when the flag was given.
    if args.include_friday:
        # Loop over each configured Friday file (morning, DDoS, PortScan).
        for key, filename in config.FRIDAY_FILES.items():
            # Build the raw file path for this Friday file.
            path = config.RAW_DIR / filename
            # Check the file exists.
            if not path.exists():
                # Stop with a clear message if it is missing.
                raise FileNotFoundError(f"Missing raw file: {path}")
            # Clean this Friday file using the Wednesday constant columns so all days share one feature set.
            cleaned, log = clean_one(path, constant_columns=constant_columns)
            # Save the cleaned Friday table as parquet.
            cleaned.to_parquet(
                config.PROCESSED_DIR / f"{key}_clean.parquet", index=False
            )
            # Add this file's audit log to the list.
            logs.append(log)

    # Write all audit logs to cleaning_summary.json.
    (config.AUDIT_DIR / "cleaning_summary.json").write_text(
        json.dumps(logs, indent=2)
    )
    # Also print the audit logs on screen.
    print(json.dumps(logs, indent=2))


# Run main() only when executed as a script, not when imported.
if __name__ == "__main__":
    # Start the cleaning pipeline.
    main()
