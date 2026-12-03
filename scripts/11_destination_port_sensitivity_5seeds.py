"""Destination Port sensitivity across Random Forest seeds 2026-2030.

Reuses the cleaning/metric functions of 07_destination_port_sensitivity.py
unchanged. Same fixed outer split and same consensus top-20 + Destination Port.
Writes outputs/evaluation/destination_port_sensitivity_5seeds.csv (+ summary).
"""
# importlib.util lets us load script 07 from its file path (its filename starts with a digit, so a normal import is not possible)
import importlib.util
# json reads the saved constant-column list and the stability summary
import json

# numpy loads saved split indices
import numpy as np
# pandas for tables and parquet reading
import pandas as pd
# Random Forest classifier, retrained here with different seeds
from sklearn.ensemble import RandomForestClassifier

# Project config with paths, tree count, file names
import config

# Build an import specification for script 07 from its path on disk
spec = importlib.util.spec_from_file_location(
    "port07", config.PROJECT_ROOT / "scripts" / "07_destination_port_sensitivity.py")
# Create an empty module object from that specification
port07 = importlib.util.module_from_spec(spec)
# Execute script 07's code inside the module so its functions (cleaning, metrics) can be reused unchanged
spec.loader.exec_module(port07)

# The five Random Forest seeds (2026-2030) used to check that the Destination Port result is not seed-specific
SEEDS = [2026, 2027, 2028, 2029, 2030]
# Load the list of constant columns found earlier in Wednesday data, to drop them identically here
const = json.loads(config.CONSTANT_COLUMNS_FILE.read_text())
# Clean Wednesday from the raw CSV but KEEP Destination Port (the main analysis drops it); only the cleaned frame is used, the second return value is discarded
wed, _ = port07.load_and_clean_with_port(config.RAW_DIR / config.WEDNESDAY_FILE, const)
# Load the main cleaned Wednesday file (without port) for comparison
main_wed = pd.read_parquet(config.PROCESSED_DIR / "Wednesday_clean.parquet")
# Safety check: the port-keeping cleaning must give the same number of rows as the main cleaning, otherwise the split indices would not line up
assert len(wed) == len(main_wed), "row count differs from main cleaned Wednesday"
# Read the consensus top-20 subsets for each method from the stability summary
cons = json.loads((config.STABILITY_DIR / "stability_summary.json").read_text())["consensus"]
# The 66 main feature names (all columns except the label)
main_feats = [c for c in main_wed.columns if c != "target"]
# Three feature-set conditions, each with Destination Port added to test its effect
conditions = {
    # Mutual-information consensus top-20 plus Destination Port
    "mutual_information_consensus_plus_port": cons["mutual_information"]["exact_top20"] + ["Destination Port"],
    # Permutation-importance consensus top-20 plus Destination Port
    "permutation_importance_consensus_plus_port": cons["permutation_importance"]["exact_top20"] + ["Destination Port"],
    # Full 66-feature baseline plus Destination Port
    "full_feature_baseline_plus_port": main_feats + ["Destination Port"],
}
# Row positions of the Wednesday development set (same fixed outer split as the main experiment)
dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
# Row positions of the Wednesday outer test set
test = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
# Clean each Friday file with the port kept, using the same constant-column list; [0] takes only the cleaned frame
friday = {k: port07.load_and_clean_with_port(config.RAW_DIR / f, const)[0]
          # Loop over the Friday file names defined in the config
          for k, f in config.FRIDAY_FILES.items()}
# Evaluation sets: Wednesday outer test plus the three Friday files (the ** unpacks the Friday dictionary)
evals = {"wednesday_outer_test": wed.iloc[test], **friday}

# Will collect one metric record per seed, condition and dataset
rows = []
# Repeat the whole experiment for each seed
for seed in SEEDS:
    # Loop over the three feature-set conditions
    for cond, feats in conditions.items():
        # Progress message; flush=True shows it immediately in long runs
        print("seed", seed, cond, flush=True)
        # Random Forest with the seed under test, project tree count, all cores, balanced class weights
        model = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=seed,
                                       n_jobs=-1, class_weight="balanced")
        # Train on the Wednesday development rows using this condition's features (including port)
        model.fit(wed.iloc[dev][feats], wed.iloc[dev]["target"])
        # Loop over each evaluation dataset
        for name, data in evals.items():
            # Predict on the evaluation data and compute metrics with script 07's function (balanced accuracy, recall, false positive rate, etc.)
            m = port07.calculate_metrics(data["target"], model.predict(data[feats]))
            # Attach identifying labels (dataset, condition, number of features, seed) to the metrics dictionary
            m.update({"dataset": name, "condition": cond, "feature_count": len(feats), "forest_seed": seed})
            # Store this record
            rows.append(m)
# Combine all records into one table
out = pd.DataFrame(rows)
# Save the full per-seed results
out.to_csv(config.EVALUATION_DIR / "destination_port_sensitivity_5seeds.csv", index=False)
# Summarise across the 5 seeds: mean and standard deviation of three metrics per dataset and condition
summ = out.groupby(["dataset", "condition"])[["balanced_accuracy", "recall", "false_positive_rate"]].agg(["mean", "std"]).round(4)
# Save the summary table
summ.to_csv(config.EVALUATION_DIR / "destination_port_sensitivity_5seeds_summary.csv")
# Print the summary for a quick check
print(summ.to_string())
