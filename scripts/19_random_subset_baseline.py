"""Random-subset baseline: do the selected subsets beat randomly chosen features?

For each subset size k, N_DRAWS random subsets of k of the 66 features are drawn
(uniformly, without replacement; drawing seeds are fixed below).  A Random Forest
(50 trees, class_weight='balanced') is trained on the Wednesday development set
exactly as in scripts 04 and 13, once for each forest seed 2026-2030, and evaluated
on the Wednesday outer test set and the Friday DDoS file.  The five results of a
subset are averaged, so each random draw has one seed-averaged value, directly
comparable with the seed-averaged mutual-information and permutation-importance
results of script 13 (performance_by_k_runs.csv).  The spread over the random draws
shows what subsets of the same size achieve without any selection method, and the
position of the two methods inside that spread is reported as a percentile.

Runs are SAVED AFTER EVERY MODEL, so the script can be stopped and restarted.
Expect len(K_VALUES) * N_DRAWS * len(RF_SEEDS) model fits (350).
Outputs:
  outputs/evaluation/random_subset_baseline_runs.csv
  outputs/evaluation/random_subset_baseline_summary.csv    (over draws, after averaging seeds)
  outputs/evaluation/random_subset_baseline_comparison.csv (MI and PI against the random range)
"""
# json saves the subsets that were drawn
import json
# time measures run time
import time
# numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# Random Forest is trained on every random subset
from sklearn.ensemble import RandomForestClassifier
# confusion_matrix for recall/FPR, roc_auc_score for ROC-AUC
from sklearn.metrics import confusion_matrix, roc_auc_score
# Project config
import config

# Subset sizes k to test
K_VALUES = [5, 10, 15, 20, 30, 40, 50]
# Number of random subsets drawn for each k
N_DRAWS = 10
# Five forest seeds (2026-2030)
RF_SEEDS = [2026, 2027, 2028, 2029, 2030]


# Helper that loads a data file stored as parquet or gzip CSV
def load(path):
    # Check whether the file exists
    if path.exists():
        # Read parquet or gzip CSV depending on file type
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, compression="gzip")
    # Fallback path: .csv.gz version for parquet paths
    alt = path.with_suffix(".csv.gz") if path.suffix == ".parquet" else path
    # Read the fallback file
    return pd.read_csv(alt, compression="gzip")


# Metrics for the attack class, including ROC-AUC from the probability score
def metrics(y, pred, score):
    # Unpack the confusion matrix (label order 0 benign, 1 attack)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # rec = recall, spec = specificity (two statements on one line)
    rec = tp / (tp + fn); spec = tn / (tn + fp)
    # Return counts, recall, false positive rate, balanced accuracy and ROC-AUC (multi-line expression)
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), recall=rec, fpr=1 - spec,
                balanced_accuracy=(rec + spec) / 2, roc_auc=float(roc_auc_score(y, score)))


# Main routine: draws the random subsets, trains/evaluates models, and summarises
def main():
    # Load the cleaned Wednesday data
    wed = load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # The 66 feature names (every column except the label)
    feats = [c for c in wed.columns if c != "target"]
    # Row positions of the Wednesday development set (training rows)
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # Row positions of the Wednesday outer test set
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    # Feature table and integer labels (two statements on one line)
    X = wed[feats]; y = wed["target"].astype("int8")
    # Development features and labels
    Xd, yd = X.iloc[dev], y.iloc[dev]
    # Load the cleaned Friday DDoS data
    ddos = load(config.PROCESSED_DIR / "friday_ddos_clean.parquet")
    # Evaluation sets, each as (features, labels): Wednesday outer test and Friday DDoS
    data = {"wednesday_outer_test": (X.iloc[tst], y.iloc[tst]),
            "friday_ddos": (ddos[feats], ddos["target"].astype("int8"))}

    # File where every finished run is saved
    out_runs = config.EVALUATION_DIR / "random_subset_baseline_runs.csv"
    # Make sure the output folder exists
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    # Load earlier runs if they exist (restart support), else start with an empty list
    rows = pd.read_csv(out_runs).to_dict("records") if out_runs.exists() else []
    # Set of (k, draw, seed) combinations already finished
    finished = {(r["k"], r["draw"], r["rf_seed"]) for r in rows}
    # Total number of model fits, progress counter and start time (three statements on one line)
    total = len(K_VALUES) * N_DRAWS * len(RF_SEEDS); n = 0; t0 = time.time()
    # Will map (k, draw) to its list of random feature names
    subsets = {}
    # Loop over subset sizes
    for k in K_VALUES:
        # Loop over the draws for this k
        for draw in range(N_DRAWS):
            # Random generator with a fixed seed that depends on k and draw, so the subsets are reproducible
            rng = np.random.default_rng(10_000 + 100 * k + draw)
            # Draw k of the 66 features without replacement and store them sorted
            subsets[(k, draw)] = sorted(rng.choice(feats, size=k, replace=False).tolist())
    # Save all drawn subsets to JSON so the draws can be checked later (multi-line expression)
    (config.EVALUATION_DIR / "random_subset_baseline_subsets.json").write_text(
        json.dumps({f"k{k}_draw{d}": v for (k, d), v in subsets.items()}, indent=1))

    # Loop over every random subset
    for (k, draw), cols in subsets.items():
        # Loop over the five forest seeds
        for rf_seed in RF_SEEDS:
            # Count this model for progress
            n += 1
            # Skip a combination that was already finished
            if (k, draw, rf_seed) in finished:
                # Go to the next combination
                continue
            # Start time of this model
            ts = time.time()
            # Build and train a Random Forest (project tree count, this seed, all cores, balanced class weights) on the development rows using only this random subset
            m = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=rf_seed, n_jobs=-1,
                                       class_weight="balanced").fit(Xd[cols], yd)
            # Evaluate on each evaluation set
            for ds, (Xe, ye) in data.items():
                # Compute metrics using predicted labels and attack probabilities
                r = metrics(ye, m.predict(Xe[cols]), m.predict_proba(Xe[cols])[:, 1])
                # Attach k, draw, seed and dataset labels
                r.update(k=k, draw=draw, rf_seed=rf_seed, dataset=ds)
                # Store the record
                rows.append(r)
            # Save all results after every model (stop/restart safe)
            pd.DataFrame(rows).to_csv(out_runs, index=False)
            # Print progress with timing (multi-line expression)
            print(f"[{n}/{total}] k={k} draw={draw} seed={rf_seed} done in {time.time()-ts:.0f}s "
                  f"(elapsed {(time.time()-t0)/60:.1f} min)", flush=True)

    # Table of all runs
    runs = pd.DataFrame(rows)
    # Average the five forest seeds for each (dataset, k, draw): one value per random subset (multi-line expression)
    per_draw = (runs.groupby(["dataset", "k", "draw"])
                [["balanced_accuracy", "recall", "fpr", "roc_auc"]].mean().reset_index())
    # Summarise over the random draws per dataset and k: mean, min and max of each metric (multi-line expression)
    summ = (per_draw.groupby(["dataset", "k"])
            .agg(draws=("draw", "nunique"), BA_mean=("balanced_accuracy", "mean"), BA_min=("balanced_accuracy", "min"),
                 BA_max=("balanced_accuracy", "max"), recall_mean=("recall", "mean"), recall_min=("recall", "min"),
                 recall_max=("recall", "max"), fpr_mean=("fpr", "mean"), auc_mean=("roc_auc", "mean"),
                 auc_min=("roc_auc", "min"), auc_max=("roc_auc", "max")).reset_index())
    # Loop over all summary columns
    for c in summ.columns:
        # Convert only metric columns (not dataset, k, draws) to percent
        if c not in ("dataset", "k", "draws"):
            # Multiply by 100 and round to 3 decimals
            summ[c] = (summ[c] * 100).round(3)
    # Save the summary
    summ.to_csv(config.EVALUATION_DIR / "random_subset_baseline_summary.csv", index=False)
    # Print the summary
    print(summ.to_string(index=False))

    # Position of the two selection methods inside the random range (script 13 runs, five seeds).
    # Path of the main experiment's runs (script 13), used to place MI and PI within the random range
    ref_path = config.EVALUATION_DIR / "performance_by_k_runs.csv"
    # Only compare if those runs exist
    if ref_path.exists():
        # Load the script 13 runs
        ref = pd.read_csv(ref_path)
        # Will collect comparison rows
        out = []
        # Loop over the two datasets and the metric used for each
        for ds, col in [("wednesday_outer_test", "balanced_accuracy"), ("friday_ddos", "recall")]:
            # Loop over subset sizes
            for k in K_VALUES:
                # Seed-averaged values of the random subsets for this dataset and k
                rnd = per_draw[(per_draw.dataset == ds) & (per_draw.k == k)][col].to_numpy()
                # Row with random minimum, mean and maximum in percent (multi-line expression)
                row = dict(dataset=ds, metric=col, k=k, random_min=100 * rnd.min(), random_mean=100 * rnd.mean(),
                           random_max=100 * rnd.max())
                # Loop over the two selection methods
                for name in ["Mutual Information", "Permutation importance"]:
                    # Mean value of the method over its seeds for this dataset, method and k
                    v = ref[(ref.dataset == ds) & (ref.method == name) & (ref.k == k)][col].mean()
                    # Store the method's mean in percent
                    row[name + "_mean"] = 100 * v
                    # share of random draws with a seed-averaged value at or below the method's value
                    # Percentile: percent of random subsets whose value is at or below the method's value
                    row[name + "_percentile"] = 100 * float((rnd <= v).mean())
                # Add the completed row to the list
                out.append(row)
        # Table of comparisons rounded to 3 decimals
        comp = pd.DataFrame(out).round(3)
        # Save the comparison
        comp.to_csv(config.EVALUATION_DIR / "random_subset_baseline_comparison.csv", index=False)
        # Print the comparison
        print(comp.to_string(index=False))


# Run only when executed directly
if __name__ == "__main__":
    # Start the experiment
    main()
