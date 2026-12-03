"""Test whether protocol / window-size features act as cross-day shortcuts.

Lead from Engelen et al. (2021): a Random Forest separated artefact flows using
Fwd Header Length and Init_Win_bytes_forward. These features, and flag counts, are in the
permutation-importance (PI) list.  Here the SAME models are retrained WITHOUT them:
  PI-20 minus drop-list, MI-20 minus drop-list, Full-66 minus drop-list
and compared with the original models (read from the 5-seed robustness file).
This is a TEST of a hypothesis, not a finding, until you have read the result.
RF: 50 trees, class_weight='balanced', seeds 2026-2030; evaluation: Wednesday outer test + Friday DDoS.
Outputs: outputs/evaluation/shortcut_ablation_runs.csv, shortcut_ablation_summary.csv
"""
# json reads the saved feature sets
import json
# numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# Random Forest is retrained with and without the suspected shortcut features
from sklearn.ensemble import RandomForestClassifier
# confusion_matrix gives TN/FP/FN/TP counts used for recall and false positive rate
from sklearn.metrics import confusion_matrix
# Project config
import config

# Suspected shortcut/artefact features to remove: window-size features, forward header length and two flag counts
DROP = ["Init_Win_bytes_forward", "Init_Win_bytes_backward", "Fwd Header Length", "URG Flag Count", "FIN Flag Count"]
# Five Random Forest seeds (2026-2030) to see how results vary across forests
RF_SEEDS = [2026, 2027, 2028, 2029, 2030]


# Helper that loads a data file stored as parquet or gzip CSV
def load(path):
    # Check whether the file exists
    if path.exists():
        # Read parquet or gzip CSV depending on file type
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, compression="gzip")
    # Fallback: read the .csv.gz version
    return pd.read_csv(path.with_suffix(".csv.gz"), compression="gzip")


# Compute metrics for attack class (label 1)
def metrics(y, p):
    # Unpack the 2x2 confusion matrix (label order 0 benign, 1 attack)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    # rec = recall (attack detection rate), spec = specificity (benign kept benign) (two statements on one line)
    rec = tp / (tp + fn); spec = tn / (tn + fp)
    # Return counts, recall, false positive rate (1 - specificity) and balanced accuracy (average of recall and specificity)
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), recall=rec, fpr=1 - spec, balanced_accuracy=(rec + spec) / 2)


# Main routine
def main():
    # Load cleaned Wednesday data
    wed = load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # The 66 feature names
    feats = [c for c in wed.columns if c != "target"]
    # Row positions of the Wednesday development set (training)
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # Row positions of the Wednesday outer test set
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    # Feature table X and integer labels y
    X, y = wed[feats], wed["target"].astype("int8")
    # Training features and labels (development rows only)
    Xd, yd = X.iloc[dev], y.iloc[dev]
    # Load the cleaned Friday DDoS data (cross-day test)
    ddos = load(config.PROCESSED_DIR / "friday_ddos_clean.parquet")
    # Evaluation sets: Wednesday outer test and Friday DDoS, each as (features, labels)
    data = {"wednesday_outer_test": (X.iloc[tst], y.iloc[tst]), "friday_ddos": (ddos[feats], ddos["target"].astype("int8"))}
    # Load the feature sets evaluated in the main experiment
    sets = json.loads((config.EVALUATION_DIR / "evaluated_feature_sets.json").read_text())
    # Three starting feature sets: MI-20 consensus, PI-20 consensus and all 66 features
    base = {"MI-20": sets["mutual_information_consensus"], "PI-20": sets["permutation_importance_consensus"], "Full-66": feats}
    # Dictionary of experimental conditions: original and ablated version of each set
    conds = {}
    # Loop over the three starting feature sets
    for name, cols in base.items():
        # Condition with the original features
        conds[f"{name} (original)"] = cols
        # Condition with the DROP features removed from the same set
        conds[f"{name} minus shortcut candidates"] = [c for c in cols if c not in DROP]
    # Print the number of features in each condition as a sanity check
    print({k: len(v) for k, v in conds.items()})
    # Will collect one result row per model and dataset
    rows = []
    # Loop over the five forest seeds
    for seed in RF_SEEDS:
        # Loop over every condition
        for name, cols in conds.items():
            # Build and train a Random Forest (project tree count, this seed, all cores, balanced class weights) on the development rows with this condition's features
            m = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=seed, n_jobs=-1,
                                       class_weight="balanced").fit(Xd[cols], yd)
            # Evaluate on each evaluation set
            for ds, (Xe, ye) in data.items():
                # Compute metrics, attach condition, feature count, seed and dataset labels, and store the record (three statements on one line)
                r = metrics(ye, m.predict(Xe[cols])); r.update(condition=name, n_features=len(cols), rf_seed=seed, dataset=ds); rows.append(r)
            # Progress message; flush=True prints immediately
            print(f"seed {seed}: {name} done", flush=True)
    # Table of all runs
    runs = pd.DataFrame(rows)
    # Make sure the output folder exists
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    # Save all per-run results
    runs.to_csv(config.EVALUATION_DIR / "shortcut_ablation_runs.csv", index=False)
    # Summarise across seeds per dataset, condition and number of features (expression spans lines)
    s = (runs.groupby(["dataset", "condition", "n_features"])
         .agg(BA_mean=("balanced_accuracy", "mean"), BA_sd=("balanced_accuracy", "std"), recall_mean=("recall", "mean"),
              recall_sd=("recall", "std"), recall_min=("recall", "min"), recall_max=("recall", "max"), fpr_mean=("fpr", "mean")).reset_index())
    # Loop over the summary columns to convert to percent
    for c in ["BA_mean", "BA_sd", "recall_mean", "recall_sd", "recall_min", "recall_max", "fpr_mean"]:
        # Multiply by 100 and round to 3 decimals
        s[c] = (s[c] * 100).round(3)
    # Save the summary table
    s.to_csv(config.EVALUATION_DIR / "shortcut_ablation_summary.csv", index=False)
    # Print the summary
    print(s.to_string(index=False))


# Run only when executed directly
if __name__ == "__main__":
    # Start the ablation
    main()
