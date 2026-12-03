"""Performance versus subset size k, with the full 66-feature model as reference.

For each k in K_VALUES and each method (MI, PI) the consensus top-k subset is built
exactly as for k = 20 in script 03 (selection count over the 20 seeds first, mean
rank second).  A Random Forest (50 trees, class_weight='balanced') is trained on the
Wednesday development set and evaluated on the Wednesday outer test and Friday DDoS
(the only informative cross-day test) for RF seeds 2026-2030.  The full 66-feature
model is trained once per seed and used as the k = 66 point / reference line.

Runs are SAVED AFTER EVERY MODEL, so the script can be stopped and restarted;
finished models are skipped.  Expect roughly (len(K_VALUES)*2+1)*5 model fits.
Outputs:
  outputs/evaluation/performance_by_k_runs.csv
  outputs/evaluation/performance_by_k_summary.csv
  outputs/figures/performance_by_k.png
"""
# time is used to report how long each model fit takes
import time
# numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# matplotlib imported first so the backend can be chosen
import matplotlib
# Non-interactive "Agg" backend: figures are saved to file, not shown
matplotlib.use("Agg")
# pyplot plotting interface
import matplotlib.pyplot as plt
# Random Forest is the classifier trained for every (method, k, seed) combination
from sklearn.ensemble import RandomForestClassifier
# confusion_matrix gives TN/FP/FN/TP counts from which recall and false positive rate are computed
from sklearn.metrics import confusion_matrix
# Project config (paths, tree count, selection seeds)
import config

# Subset sizes k to test; k = 66 (all features) is added separately as the reference
K_VALUES = [5, 10, 15, 20, 30, 40, 50]
# Five Random Forest seeds, so performance can be reported as mean +/- SD over seeds
RF_SEEDS = [2026, 2027, 2028, 2029, 2030]
# Method display name mapped to the key used in ranking file names
METHODS = {"Mutual Information": "mutual_information", "Permutation importance": "permutation_importance"}
# Plot colours for the two methods and the full-feature baseline
COLORS = {"Mutual Information": "#20808D", "Permutation importance": "#A84B2F", "Full-feature baseline (66)": "#4D4D4D"}
# The two evaluation sets: Wednesday outer test and Friday DDoS (the only informative cross-day test, see docstring)
EVAL_SETS = ["wednesday_outer_test", "friday_ddos"]


# Builds the consensus top-k subset of one selection method
def consensus_top_k(method_key, k):
    # Docstring explaining the rule is the same as script 03 but for any k
    """Same rule as script 03, generalised to any k."""
    # Read all 20 per-seed ranking files of this method, keeping only the feature name and its rank
    rows = [pd.read_csv(config.RANKINGS_DIR / f"seed_{s}_{method_key}.csv")[["feature", "rank"]] for s in config.SEEDS]
    # Stack the 20 ranking tables into one long table
    allr = pd.concat(rows, ignore_index=True)
    # Per feature: selection_count = in how many seeds it was in the top k, and average_rank = its mean rank across seeds
    summ = allr.groupby("feature").agg(selection_count=("rank", lambda v: int((v <= k).sum())),
                                       average_rank=("rank", "mean")).reset_index()
    # Sort by most-often selected first, then by best (lowest) mean rank, then alphabetically as a deterministic tie-breaker
    summ = summ.sort_values(["selection_count", "average_rank", "feature"], ascending=[False, True, True])
    # Return the names of the first k features, i.e. the consensus subset
    return summ.head(k)["feature"].tolist()


# Helper to load a data file whether it is stored as parquet or gzip CSV
def load(path):
    # Check whether the file exists at the given path
    if path.exists():
        # Read parquet if the file is parquet, otherwise read a gzip-compressed CSV
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, compression="gzip")
    # If the path does not exist, fall back to a .csv.gz version of the name (for parquet paths)
    alt = path.with_suffix(".csv.gz") if path.suffix == ".parquet" else path
    # Read the fallback file as gzip CSV
    return pd.read_csv(alt, compression="gzip")


# Compute classification metrics for the attack class (label 1)
def metrics(y, pred):
    # Unpack the 2x2 confusion matrix (fixed label order 0=benign, 1=attack) into TN, FP, FN, TP
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # rec = recall (attack detection rate) and spec = specificity (benign correctly kept benign)
    rec = tp / (tp + fn); spec = tn / (tn + fp)
    # Return counts plus recall, false positive rate (1 - specificity) and balanced accuracy (mean of recall and specificity)
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), recall=rec, fpr=1 - spec, balanced_accuracy=(rec + spec) / 2)


# Main routine that runs all experiments
def main():
    # Load the cleaned Wednesday data
    wed = load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # The 66 feature names (everything except the label)
    feats = [c for c in wed.columns if c != "target"]
    # Row positions of the Wednesday development (training) set
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # Row positions of the Wednesday outer test set
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    # X = feature table, y = labels as small integers
    X = wed[feats]; y = wed["target"].astype("int8")
    # Training features and labels (development rows only)
    Xd, yd = X.iloc[dev], y.iloc[dev]
    # Load the cleaned Friday DDoS data for cross-day evaluation
    ddos = load(config.PROCESSED_DIR / "friday_ddos_clean.parquet")
    # Dictionary of evaluation sets: each maps to a (features, labels) pair
    data = {"wednesday_outer_test": (X.iloc[tst], y.iloc[tst]), "friday_ddos": (ddos[feats], ddos["target"].astype("int8"))}

    # List of conditions to run, each as (name, k, feature list); starts with the full 66-feature baseline
    conditions = [("Full-feature baseline (66)", 66, feats)]
    # Loop over the two selection methods
    for name, key in METHODS.items():
        # Loop over every subset size k
        for k in K_VALUES:
            # Add this method's consensus top-k subset as a condition
            conditions.append((name, k, consensus_top_k(key, k)))

    # File where every finished model run is saved
    out_runs = config.EVALUATION_DIR / "performance_by_k_runs.csv"
    # Make sure the output folder exists
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    # If a previous run exists, load its results so finished models can be skipped (restart support)
    done = pd.read_csv(out_runs) if out_runs.exists() else pd.DataFrame()
    # Convert any previous results to a list of dictionaries to which new results are appended
    rows = done.to_dict("records")
    # Set of (method, k, seed) triples that are already finished
    finished = {(r["method"], r["k"], r["rf_seed"]) for r in rows}
    # Total number of model fits, a progress counter n and the start time (three statements on one line)
    total = len(conditions) * len(RF_SEEDS); n = 0; t0 = time.time()
    # Loop over the five Random Forest seeds
    for seed in RF_SEEDS:
        # Loop over every condition
        for name, k, cols in conditions:
            # Count this model for the progress display
            n += 1
            # Skip models that were already trained in an earlier run
            if (name, k, seed) in finished:
                # Move on to the next condition without retraining
                continue
            # Start time of this model for timing
            ts = time.time()
            # Build and train a Random Forest with the seed, project tree count, all cores and balanced class weights, using only this condition's features on the development set
            m = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=seed, n_jobs=-1,
                                       class_weight="balanced").fit(Xd[cols], yd)
            # Evaluate the trained model on each evaluation set
            for ds, (Xe, ye) in data.items():
                # Predict with this condition's columns and compute metrics
                r = metrics(ye, m.predict(Xe[cols]))
                # Add identifying information (method, k, seed, dataset) to the metrics
                r.update(method=name, k=k, rf_seed=seed, dataset=ds)
                # Store this result
                rows.append(r)
            # Save all results to disk after every model so the script can be stopped and restarted safely
            pd.DataFrame(rows).to_csv(out_runs, index=False)
            # Print progress with the time this model took and total elapsed minutes
            print(f"[{n}/{total}] {name} k={k} seed={seed} done in {time.time()-ts:.0f}s (elapsed {(time.time()-t0)/60:.1f} min)", flush=True)

    # Table of all runs
    runs = pd.DataFrame(rows)
    # Summarise by dataset, method and k across the five seeds (the expression spans several lines)
    summ = (runs.groupby(["dataset", "method", "k"])
            .agg(seeds=("rf_seed", "nunique"), BA_mean=("balanced_accuracy", "mean"), BA_sd=("balanced_accuracy", "std"),
                 recall_mean=("recall", "mean"), recall_sd=("recall", "std"), recall_min=("recall", "min"),
                 recall_max=("recall", "max"), fpr_mean=("fpr", "mean")).reset_index())
    # Convert the summary columns to percentages
    for c in ["BA_mean", "BA_sd", "recall_mean", "recall_sd", "recall_min", "recall_max", "fpr_mean"]:
        # Multiply by 100 and round to 3 decimals
        summ[c] = (summ[c] * 100).round(3)
    # Save the summary table
    summ.to_csv(config.EVALUATION_DIR / "performance_by_k_summary.csv", index=False)

    # Clean white-grid plotting style
    plt.style.use("seaborn-v0_8-whitegrid")
    # One figure with two panels, one per evaluation set
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    # Panels to draw: dataset, metric prefix and title (Wednesday balanced accuracy, Friday DDoS recall)
    panels = [("wednesday_outer_test", "BA", "Wednesday outer test: balanced accuracy (%)"),
              ("friday_ddos", "recall", "Friday DDoS: attack recall (%)")]
    # Rows of the summary that belong to the full 66-feature baseline
    full = summ[summ.method.str.startswith("Full")]
    # Loop over the panels
    for ax, (ds, col, title) in zip(axes, panels):
        # The baseline's summary row for this dataset
        f = full[full.dataset == ds].iloc[0]
        # Baseline mean and SD for this panel's metric
        fm, fs = f[f"{col}_mean"], f[f"{col}_sd"]
        # Draw a dashed horizontal reference line at the baseline mean
        ax.axhline(fm, color=COLORS["Full-feature baseline (66)"], ls="--", lw=1.6, label="Full-feature baseline (66)")
        # Shade the baseline mean +/- 1 SD
        ax.axhspan(fm - fs, fm + fs, color=COLORS["Full-feature baseline (66)"], alpha=0.12)
        # Plot the baseline as a square marker with error bar at x = 66
        ax.errorbar([66], [fm], yerr=[fs], fmt="s", color=COLORS["Full-feature baseline (66)"], capsize=4, ms=7, zorder=5)
        # Loop over the two methods
        for name in METHODS:
            # Summary rows for this dataset and method, ordered by k
            d = summ[(summ.dataset == ds) & (summ.method == name)].sort_values("k")
            # Line of mean performance against k
            ax.plot(d.k, d[f"{col}_mean"], marker="o", lw=2, color=COLORS[name], label=name)
            # Shaded band of mean +/- 1 SD across the 5 seeds
            ax.fill_between(d.k, d[f"{col}_mean"] - d[f"{col}_sd"], d[f"{col}_mean"] + d[f"{col}_sd"], color=COLORS[name], alpha=0.15)
        # Set x-ticks at all k values plus 66 and label the last one "66 (all)" (two statements on one line)
        ax.set_xticks(K_VALUES + [66]); ax.set_xticklabels([str(k) for k in K_VALUES] + ["66\n(all)"])
        # Set panel title and x-axis label (two statements on one line)
        ax.set_title(title, fontsize=10.5); ax.set_xlabel("Number of selected features k")
        # Hide the top and right borders
        ax.spines[["top", "right"]].set_visible(False)
    # Label the y-axis on the left panel only
    axes[0].set_ylabel("Mean over 5 RF seeds (band = ±1 SD)")
    # Legend on the left panel
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    # Overall figure title
    fig.suptitle("Performance versus number of selected features, with the full 66-feature model as reference")
    # Adjust spacing
    fig.tight_layout()
    # Save the figure at 200 dpi
    fig.savefig(config.FIGURES_DIR / "performance_by_k.png", dpi=200)
    # Print the full summary table
    print(summ.to_string(index=False))


# Run main() only when the script is executed directly, not when imported
if __name__ == "__main__":
    # Start the experiment
    main()
