"""Clean all CICIDS2017 day files and keep the attack family of every flow.

Used by the leave-one-attack-family-out (LOFO) experiment (scripts 28-31).

Cleaning rules are the same as in 01_clean_data.py (strip column names, drop
'Fwd Header Length.1', infinite or missing values removed, rows whose feature
vector carries both labels removed, exact duplicates removed, Destination Port
and the Wednesday constant columns dropped). Three things are new (the third, orig_row, lets the experiment split rows in
contiguous blocks, which is closer to a time-ordered split than a random one):
  1. the raw label is kept and mapped to an attack family;
  2. conflicting and duplicate vectors are also removed ACROSS files, so that
     the same flow cannot sit in a training portion and in the held-out family;
  3. the position of each flow in its raw file is kept (column orig_row).

Run once from the project root:  python scripts/28_clean_all_days_with_families.py
Needs: all eight MachineLearningCSV day files under data/raw (subfolders are searched) and
outputs/audit/constant_columns.json (written by 01_clean_data.py).
"""
# json reads the constant-column list and writes the cleaning log.
import json
# re (regular expressions) maps raw label text to attack families.
import re

# numpy supplies infinity values for the clean-up.
import numpy as np
# pandas does the table work.
import pandas as pd

# Project paths and settings from config.py.
import config

# Output file: the cleaned all-days dataset used by scripts 29-33.
OUT_FILE = config.PROCESSED_DIR / "all_days_family_clean.parquet"
# CSV listing how many flows each file/family has before and after cleaning.
COUNTS_FILE = config.AUDIT_DIR / "lofo_family_counts.csv"
# JSON log of what the cleaning removed.
LOG_FILE = config.AUDIT_DIR / "lofo_cleaning_log.json"

# Raw label (lower case, punctuation and non-ASCII characters removed) -> family.
# Related attacks are grouped so that a held-out family has no close relative
# in the training data (DoS and DDoS are both flooding attacks).
# Ordered (pattern, family) rules; the first pattern that matches a label decides its family.
FAMILY_RULES = [
    (r"^benign$", "benign"),
    (r"dos hulk|dos goldeneye|dos slowloris|dos slowhttptest|^ddos$", "flooding"),
    (r"^portscan$", "portscan"),
    (r"^bot$", "bot"),
    (r"ftp-?patator|ssh-?patator", "patator"),
    (r"web attack", "web_attack"),
    (r"heartbleed", "heartbleed"),
    (r"infiltration", "infiltration"),
]


# Turns a raw label into a simple comparable form.
def normalise_label(label):
    # Lower-case the label and replace anything except letters, digits, hyphen and space with a space (removes odd characters).
    text = re.sub(r"[^a-z0-9\- ]+", " ", str(label).lower())
    # Collapse repeated spaces and trim the ends.
    return re.sub(r"\s+", " ", text).strip()


# Maps one raw label to its attack family.
def to_family(label):
    # Normalise the label first so the patterns match.
    text = normalise_label(label)
    # Try each rule in order.
    for pattern, family in FAMILY_RULES:
        # Does the pattern occur in the label?
        if re.search(pattern, text):
            # First match wins: return that family.
            return family
    # No rule matched, so stop rather than silently mislabel a flow.
    raise ValueError(f"Label not mapped to a family: {label!r}")


# Cleans one day file and returns the cleaned table plus a small log.
def clean_file(path, constant_columns):
    # Read the raw CSV (low_memory=False avoids mixed-type guessing on large files).
    raw = pd.read_csv(path, low_memory=False)
    # Strip stray spaces from column names (CICIDS2017 names have them).
    raw.columns = [str(c).strip() for c in raw.columns]
    # Drop the duplicate column(s) listed in config, only if present.
    raw = raw.drop(
        columns=[c for c in config.DUPLICATE_COLUMNS if c in raw.columns]
    )
    # Keep the raw label text, trimmed.
    raw_label = raw["Label"].astype(str).str.strip()
    # Map every raw label to its family.
    family = raw_label.map(to_family)
    # All columns except Label are candidate features.
    feature_columns = [c for c in raw.columns if c != "Label"]
    # Force every feature to numeric; unparseable text becomes missing.
    X = raw[feature_columns].apply(pd.to_numeric, errors="coerce")
    # Treat infinite values as missing.
    X = X.replace([np.inf, -np.inf], np.nan)
    # Mark rows with no missing value in any feature.
    ok = ~X.isna().any(axis=1)
    # Remember each kept flow's position in the raw file (row order is roughly time order).
    orig_row = raw.index[ok].to_numpy()  # position in the raw file (row order ~ time)
    # Keep only the complete rows and renumber them.
    X = X.loc[ok].reset_index(drop=True)
    # Keep the raw labels of the same rows.
    raw_label = raw_label.loc[ok].reset_index(drop=True)
    # Keep the families of the same rows.
    family = family.loc[ok].reset_index(drop=True)
    # Binary target: 0 for benign, 1 for any attack family.
    target = (family != "benign").astype("int8")

    # Same order as 01_clean_data.py: hash includes Destination Port.
    # Fingerprint of each feature vector (including Destination Port, as in the earlier cleaning), used later to find duplicates and conflicts.
    feature_hash = pd.util.hash_pandas_object(X, index=False).astype("uint64")
    # Row count after missing/infinite removal, for the log.
    n_after_missing = len(X)

    # Drop the excluded columns (Destination Port, Label) and the Wednesday constant columns, where present.
    out = X.drop(
        columns=[c for c in config.EXCLUDE_COLUMNS + list(constant_columns)
                 if c in X.columns]
    )
    # Attach the binary target.
    out["target"] = target.to_numpy()
    # Attach the attack family.
    out["family"] = family.to_numpy()
    # Attach the raw label text.
    out["raw_label"] = raw_label.to_numpy()
    # Record which day file the flow came from.
    out["source_file"] = path.name
    # Attach the original row position (used for block splitting).
    out["orig_row"] = orig_row.astype("int32")
    # Attach the vector fingerprint for cross-file de-duplication.
    out["vec_hash"] = feature_hash.to_numpy()
    # Return the cleaned table and a log entry with raw and post-missing row counts.
    return out, {"file": path.name, "raw_rows": int(len(raw)),
                 "rows_after_missing_removed": int(n_after_missing)}


# Runs the whole cleaning pipeline.
def main():
    # Load the constant columns found earlier on cleaned Wednesday data.
    constant_columns = json.loads(config.CONSTANT_COLUMNS_FILE.read_text())
    # Dictionary to hold each day file once.
    found = {}
    # Search the raw folder for day files, sorted by name.
    for f in sorted(config.RAW_DIR.rglob("*orking*ours*.csv"), key=lambda p: p.name):
        # Keep only the first copy of each file name, in case a file is stored twice.
        found.setdefault(f.name.lower(), f)  # each day file once, even if copied
    # List of the unique day files.
    files = list(found.values())
    # The dataset has eight day files; check the count.
    if len(files) != 8:
        # Warn if the count is different.
        print("WARNING: expected 8 day files, found", len(files))
    # Print a header line.
    print("Raw files found:")
    # Loop over the files found.
    for f in files:
        # Show each file name.
        print("  ", f.name)

    # Lists for the cleaned parts and their logs.
    parts, logs = [], []
    # Loop over the day files.
    for path in files:
        # Show progress (flush so it appears at once).
        print("Cleaning", path.name, flush=True)
        # Clean this file.
        part, log = clean_file(path, constant_columns)
        # Keep the cleaned table.
        parts.append(part)
        # Keep its log entry.
        logs.append(log)
    # Stack all days into one table.
    data = pd.concat(parts, ignore_index=True)
    # Free memory by deleting the separate parts.
    del parts

    # Per file and family row counts before cross-file removal, for the audit table.
    before = data.groupby(["source_file", "family"]).size().rename("after_missing_removed")

    # Conflict check below: the same feature vector must not carry both labels.
    # Vectors that carry both a benign and an attack label, anywhere in the data.
    # Number of distinct target values for each vector fingerprint.
    n_labels = data.groupby("vec_hash")["target"].nunique()
    # Flag rows whose vector appears with both benign and attack labels.
    conflict = data["vec_hash"].isin(n_labels[n_labels > 1].index)
    # Count how many rows are flagged.
    n_conflict = int(conflict.sum())
    # Remove the conflicting rows and renumber.
    data = data.loc[~conflict].reset_index(drop=True)

    # Exact duplicates anywhere in the data (first occurrence kept; files are
    # processed in name order, which puts Friday files before the weekday
    # files, so state this order in the thesis if it matters).
    # Mark repeated vectors; the first occurrence is kept.
    dup = data["vec_hash"].duplicated(keep="first")
    # Count the duplicates.
    n_dup = int(dup.sum())
    # Remove the duplicates and renumber.
    data = data.loc[~dup].reset_index(drop=True)

    # The feature columns are all columns that are not metadata or the fingerprint.
    feature_columns = [c for c in data.columns
                       if c not in ("target", "family", "raw_label",
                                    "source_file", "vec_hash", "orig_row")]
    # Store features as 32-bit floats to save memory.
    data[feature_columns] = data[feature_columns].astype("float32")
    # The fingerprint is no longer needed.
    data = data.drop(columns=["vec_hash"])

    # Per file and family counts after cleaning.
    after = data.groupby(["source_file", "family"]).size().rename("final_rows")
    # Join before and after counts, fill missing with 0, make integers.
    counts = pd.concat([before, after], axis=1).fillna(0).astype(int).reset_index()
    # Save the audit counts.
    counts.to_csv(COUNTS_FILE, index=False)
    # Final rows per family over all files.
    totals = data.groupby("family").size().rename("final_rows_all_files")
    # Print a heading.
    print("\nCounts per file and family (after missing removal -> final):")
    # Print the per file and family counts.
    print(counts.to_string(index=False))
    # Print a heading.
    print("\nFinal rows per family (all files):")
    # Print the totals per family.
    print(totals.to_string())
    # Print the number of features and rows.
    print(f"\nFeatures: {len(feature_columns)}; rows: {len(data):,}")
    # Print how many conflicting and duplicate rows were removed.
    print(f"Conflicting-label rows removed: {n_conflict:,}; duplicate rows removed: {n_dup:,}")

    # Save the cleaned dataset as parquet.
    data.to_parquet(OUT_FILE, index=False)
    # Write the cleaning log as JSON.
    LOG_FILE.write_text(json.dumps(
        {"files": logs, "conflicting_rows_removed": n_conflict,
         "duplicate_rows_removed": n_dup, "final_rows": int(len(data)),
         "features": feature_columns}, indent=2))
    # Confirm where the dataset was saved.
    print("Saved", OUT_FILE)


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    # Start the cleaning.
    main()
