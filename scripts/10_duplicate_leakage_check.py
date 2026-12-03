"""How much do duplicate 66-feature vectors inflate the results?

Duplicates were removed while Destination Port was still in the row. After the
port and constant columns are dropped, some rows are identical across files.
This script re-scores the SAME trained models (seed 2026, same as script 04)
on (a) all evaluation rows and (b) only rows whose 66-feature vector does not
occur in the Wednesday development set. No data are changed.
Writes outputs/evaluation/duplicate_leakage_check.csv
"""
# json is used to read the saved stability summary (consensus subsets) from disk
import json

# numpy loads the saved split index arrays and builds boolean masks
import numpy as np
# pandas reads the cleaned parquet files and hashes rows
import pandas as pd
# Random Forest is the classifier whose predictions are re-scored here
from sklearn.ensemble import RandomForestClassifier
# Balanced accuracy and recall are the two metrics reported in the leakage check
from sklearn.metrics import balanced_accuracy_score, recall_score

# Project config: folder paths, number of trees and the outer-test seed
import config

# Load the cleaned Wednesday data (the development/test data; Destination Port and constant columns already dropped)
W = pd.read_parquet(config.PROCESSED_DIR / "Wednesday_clean.parquet")
# All 66 feature names = every column except the label column "target"
feats_all = [c for c in W.columns if c != "target"]
# Row positions of the Wednesday development set (the training part of the fixed outer split)
dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
# Row positions of the Wednesday outer test set (held out from the development set)
test = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
# Read the stored consensus feature subsets for each selection method from the stability summary JSON
cons = json.loads((config.STABILITY_DIR / "stability_summary.json").read_text())["consensus"]
# Three feature-set conditions to compare: MI consensus top-20, permutation-importance consensus top-20, and all features as baseline
conds = {"mutual_information_consensus": cons["mutual_information"]["exact_top20"],
         # Second condition: exact top-20 consensus subset chosen by permutation importance
         "permutation_importance_consensus": cons["permutation_importance"]["exact_top20"],
         # Third condition: the full feature baseline using all 66 features
         "full_feature_baseline": feats_all}


# Helper that fingerprints each row so identical feature vectors can be detected across files
def hashes(df):
    # Hash each row's 66 feature values into one uint64 number; index is ignored so only feature values matter (equal hash = identical feature vector)
    return pd.util.hash_pandas_object(df[feats_all], index=False).astype("uint64")


# Set of hashes of every row in the Wednesday development set; used to test whether an evaluation row also appears in training data
dev_hash = set(hashes(W.iloc[dev]))
# Dictionary of evaluation datasets, starting with the Wednesday outer test split
evals = {"wednesday_outer_test": W.iloc[test]}
# Loop over the three Friday files, which serve as extra evaluation datasets
for k in ["friday_morning", "friday_ddos", "friday_portscan"]:
    # Read each cleaned Friday file from parquet and store it under its name
    evals[k] = pd.read_parquet(config.PROCESSED_DIR / f"{k}_clean.parquet")

# Will collect one result record per (condition, dataset, subset)
rows = []
# Loop over the three feature-set conditions
for cond, feats in conds.items():
    # Build a Random Forest with the project-wide tree count, the same seed as the main outer test (2026), all CPU cores, and balanced class weights to handle class imbalance
    model = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES,
                                   random_state=config.OUTER_TEST_SEED, n_jobs=-1,
                                   class_weight="balanced")
    # Train on the Wednesday development rows using only this condition's features; the SAME models as the main experiment, so nothing about training changes
    model.fit(W.iloc[dev][feats], W.iloc[dev]["target"])
    # Loop over each evaluation dataset (Wednesday test and the three Friday files)
    for name, data in evals.items():
        # Boolean array: True where the row's feature vector also exists in the Wednesday development set (potential duplicate leakage)
        seen = hashes(data).isin(dev_hash).to_numpy()
        # Predict labels for the whole evaluation file once; later subsets just slice these predictions
        pred = model.predict(data[feats])
        # Score twice: on all rows, and on only rows whose feature vector is NOT in the development set (mask is the negation of seen)
        for subset, mask in [("all rows", np.ones(len(data), bool)), ("rows not in Wednesday dev", ~seen)]:
            # True labels for the rows selected by the mask
            y = data["target"].to_numpy()[mask]
            # Store one result row: dataset, condition, subset, row count and the share of the file kept by the mask
            rows.append({"dataset": name, "condition": cond, "subset": subset, "rows": int(mask.sum()),
                         "share_of_file": float(mask.mean()),
                         "balanced_accuracy": balanced_accuracy_score(y, pred[mask]),
                         # Balanced accuracy and recall (attack detection rate) on the same masked rows; zero_division=0 avoids errors if no positive rows exist
                         "recall": recall_score(y, pred[mask], zero_division=0)})
# Turn the list of result records into a table
out = pd.DataFrame(rows)
# Save the table as CSV so the leakage effect can be cited in the thesis
out.to_csv(config.EVALUATION_DIR / "duplicate_leakage_check.csv", index=False)
# Print the table rounded to 4 decimals for a quick check
print(out.round(4).to_string(index=False))
