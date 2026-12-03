"""ROC-AUC of the consensus models, by subset size.

Same models as script 13 (consensus top-k subsets of mutual information and
permutation importance for each k, plus the full 66-feature model; Random Forest,
50 trees, class_weight='balanced', forest seeds 2026-2030, trained on the Wednesday
development set).  Instead of hard predictions, the forest's attack probability
(predict_proba) is scored with the area under the ROC curve on the Wednesday outer
test set and on the three Friday files.  AUC does not depend on the 0.5 decision
threshold, so it shows whether the ranking of flows by attack probability is
informative even where recall at the default threshold is low.

Runs are SAVED AFTER EVERY MODEL, so the script can be stopped and restarted.
Expect (2 * len(K_VALUES) + 1) * 5 model fits.
Outputs:
  outputs/evaluation/roc_auc_by_k_runs.csv
  outputs/evaluation/roc_auc_by_k_summary.csv
"""
# time is used only for progress/elapsed-time messages, never for results
import time
# numpy for the saved split index arrays; pandas for tables and CSV output
import numpy as np, pandas as pd
# the classifier used for every model in this script (Random Forest)
from sklearn.ensemble import RandomForestClassifier
# roc_auc_score = threshold-free ranking quality of attack probabilities
from sklearn.metrics import roc_auc_score
# project paths and constants (rankings dir, seeds, tree count, Friday files)
import config

# subset sizes tested: top-k features per ranking method
K_VALUES = [5, 10, 15, 20, 30, 40, 50]
# five forest seeds; results are averaged over these so the seed SD can be reported
RF_SEEDS = [2026, 2027, 2028, 2029, 2030]
# display name -> file-name key of each ranking method
METHODS = {"Mutual Information": "mutual_information", "Permutation importance": "permutation_importance"}


# builds the consensus top-k feature list for one ranking method
def consensus_top_k(method_key, k):
    """Same rule as scripts 03 and 13."""
    # load every seed's ranking (feature, rank) for this method, one table per feature-selection seed
    rows = [pd.read_csv(config.RANKINGS_DIR / f"seed_{s}_{method_key}.csv")[["feature", "rank"]] for s in config.SEEDS]
    # stack the per-seed tables into one long table
    allr = pd.concat(rows, ignore_index=True)
    # per feature: selection_count = in how many seeds its rank was within the top k; average_rank = mean rank
    summ = allr.groupby("feature").agg(selection_count=("rank", lambda v: int((v <= k).sum())),
                                       average_rank=("rank", "mean")).reset_index()
    # order by most-often-selected, then best average rank, then name (name makes ties deterministic)
    summ = summ.sort_values(["selection_count", "average_rank", "feature"], ascending=[False, True, True])
    # keep the first k features as the consensus subset
    return summ.head(k)["feature"].tolist()


# reads a processed data file, accepting parquet or a gzipped CSV
def load(path):
    # use the file as given when it exists
    if path.exists():
        # parquet reader for .parquet files, otherwise gzipped CSV
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, compression="gzip")
    # otherwise fall back to the .csv.gz twin of a parquet path (or the same path)
    alt = path.with_suffix(".csv.gz") if path.suffix == ".parquet" else path
    # read the fallback gzipped CSV
    return pd.read_csv(alt, compression="gzip")


# entry point: build data, fit all models, write results
def main():
    # load the cleaned Wednesday data, which holds the development and outer-test rows
    wed = load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # feature columns = every column except the label
    feats = [c for c in wed.columns if c != "target"]
    # row positions of the Wednesday outer development set (training data)
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # row positions of the Wednesday outer test set (held out)
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    # separate features X and 0/1 attack label y
    X = wed[feats]; y = wed["target"].astype("int8")
    # training set used to fit every forest
    Xd, yd = X.iloc[dev], y.iloc[dev]
    # evaluation sets: first the Wednesday outer test set
    data = {"wednesday_outer_test": (X.iloc[tst], y.iloc[tst])}
    # add each Friday file as an extra, independent test set
    for name, fname in config.FRIDAY_FILES.items():
        # load one cleaned Friday file
        f = load(config.PROCESSED_DIR / f"{name}_clean.parquet")
        # store its features and label under the file name
        data[name] = (f[feats], f["target"].astype("int8"))

    # list of (method, k, columns); first the full 66-feature baseline
    conditions = [("Full-feature baseline (66)", 66, feats)]
    # then, for each ranking method...
    for name, key in METHODS.items():
        # ...and each subset size
        for k in K_VALUES:
            # add the method's consensus top-k columns as one condition
            conditions.append((name, k, consensus_top_k(key, k)))

    # file holding every individual run, so interrupted runs can resume
    out_runs = config.EVALUATION_DIR / "roc_auc_by_k_runs.csv"
    # make sure the output folder exists
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    # resume: reload runs already saved, otherwise start empty
    rows = pd.read_csv(out_runs).to_dict("records") if out_runs.exists() else []
    # set of (method, k, seed) already finished, used to skip them
    finished = {(r["method"], r["k"], r["rf_seed"]) for r in rows}
    # total fits expected, a fit counter and a start time for progress messages
    total = len(conditions) * len(RF_SEEDS); n = 0; t0 = time.time()
    # outer loop over forest seeds
    for seed in RF_SEEDS:
        # inner loop over the conditions (baseline and each method/k)
        for name, k, cols in conditions:
            # advance the progress counter
            n += 1
            # skip a model that was already run before an interruption
            if (name, k, seed) in finished:
                # go to the next condition
                continue
            # start time for this fit
            ts = time.time()
            # random forest with the configured tree count, this seed, all CPU cores and balanced class weights; fitted on the development set restricted to this condition's columns
            m = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=seed, n_jobs=-1,
                                       class_weight="balanced").fit(Xd[cols], yd)
            # score the fitted model on each evaluation set
            for ds, (Xe, ye) in data.items():
                # AUC of the predicted attack probability (column 1 = attack class) against the true labels
                auc = float(roc_auc_score(ye, m.predict_proba(Xe[cols])[:, 1]))
                # record one result row for this model and dataset
                rows.append(dict(method=name, k=k, rf_seed=seed, dataset=ds, roc_auc=auc))
            # save after every model so the script can be restarted
            pd.DataFrame(rows).to_csv(out_runs, index=False)
            # progress message with timings
            print(f"[{n}/{total}] {name} k={k} seed={seed} done in {time.time()-ts:.0f}s "
                  f"(elapsed {(time.time()-t0)/60:.1f} min)", flush=True)

    # all rows (old and new) as a table
    runs = pd.DataFrame(rows)
    # summarise per dataset, method and k, across the forest seeds
    summ = (runs.groupby(["dataset", "method", "k"])
            .agg(seeds=("rf_seed", "nunique"), auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std"),
                 auc_min=("roc_auc", "min"), auc_max=("roc_auc", "max")).reset_index())
    # convert AUC statistics to percentages
    for c in ["auc_mean", "auc_sd", "auc_min", "auc_max"]:
        # express as percent, rounded to 3 decimals
        summ[c] = (summ[c] * 100).round(3)
    # write the summary table
    summ.to_csv(config.EVALUATION_DIR / "roc_auc_by_k_summary.csv", index=False)
    # print the summary to the console
    print(summ.to_string(index=False))


# run main() only when executed as a script
if __name__ == "__main__":
    # start the experiment
    main()
