"""Evaluate the consensus subsets of four selection methods with two classifiers.

Design (fixed before the results were seen)
  Selection methods : mutual information, permutation importance, Gini importance,
                      RFE with a Random Forest (rankings from scripts 02 and 21).
  Subsets           : the consensus top-k subset of each method for k = 5, 10, 15, 20,
                      30, 40, 50 (outputs/stability/consensus_subsets_by_k.json,
                      written by script 22), plus the full feature set as reference.
  Classifiers       : Random Forest (50 trees, class_weight='balanced') and XGBoost.
                      XGBoost settings are fixed, NOT tuned:
                        n_estimators=100, max_depth=6, learning_rate=0.3,
                        subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                        scale_pos_weight = (benign rows / attack rows) in the training set.
                      subsample and colsample_bytree below 1 make the seed matter
                      (with the defaults of 1.0 every XGBoost seed gives the same model).
                      Neither classifier's hyper-parameters are tuned on any data.
  Training          : the Wednesday development rows, forest/boosting seeds 2026-2030.
  Evaluation        : the Wednesday outer test set and each of the three Friday files,
                      kept separate and never pooled.
  Metrics           : recall, false-positive rate, balanced accuracy, ROC-AUC,
                      precision, F1, accuracy and the confusion counts.

Decision rule: the class is model.predict() (as in every earlier script). For a Random Forest this sends an
exact 25/50 vote tie to the benign class; thresholding the probability with >= 0.5 would send it to the attack class
and gives different recall on Friday DDoS. ROC-AUC uses the probability and is not affected.

Runs are SAVED AFTER EVERY MODEL, so the script can be stopped and restarted.
Expect 2 classifiers * (4 methods * 7 sizes + 1) * 5 seeds = 290 model fits.

Usage
  python 23_evaluate_4methods_2classifiers.py                      everything
  python 23_evaluate_4methods_2classifiers.py --classifiers rf     Random Forest only
  python 23_evaluate_4methods_2classifiers.py --seeds 2026         one seed (timing pilot)
  python 23_evaluate_4methods_2classifiers.py --quick 20000        smoke test on samples;
                                                                   writes *_quick.csv

Outputs
  outputs/evaluation/v2_evaluation_runs.csv
  outputs/evaluation/v2_evaluation_summary.csv
"""
# command-line options
import argparse
# json to read the consensus subsets written by script 22
import json
# time for progress messages only
import time

# numpy for loading split indices and sampling
import numpy as np
# pandas for tables
import pandas as pd
# Random Forest classifier
from sklearn.ensemble import RandomForestClassifier
# confusion counts and ROC-AUC for the metrics
from sklearn.metrics import confusion_matrix, roc_auc_score

# project paths and constants
import config

# subset sizes tested
K_VALUES = [5, 10, 15, 20, 30, 40, 50]
# five training seeds; results are averaged over them and the seed SD is kept for the reading rule
SEEDS = [2026, 2027, 2028, 2029, 2030]
# display name -> ranking key of the four selection methods
METHODS = {
    "Mutual Information": "mutual_information",
    "Permutation importance": "permutation_importance",
    "Gini importance": "gini_importance",
    "RFE (Random Forest)": "rfe_random_forest",
}
# short command-line code -> classifier name
CLASSIFIERS = {"rf": "Random Forest", "xgb": "XGBoost"}
# label of the reference condition that uses all 66 features
FULL_NAME = "Full-feature baseline (66)"


# reads a processed file, accepting parquet or gzipped CSV
def load(path):
    # use the file when it exists
    if path.exists():
        # parquet reader for .parquet, otherwise gzipped CSV
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, compression="gzip")
    # otherwise fall back to the .csv.gz twin of a parquet path
    alt = path.with_suffix(".csv.gz") if path.suffix == ".parquet" else path
    # read the fallback gzipped CSV
    return pd.read_csv(alt, compression="gzip")


# creates an unfitted classifier of the requested type with the given seed
def make_model(classifier, seed, y_train):
    # Random Forest branch
    if classifier == "Random Forest":
        # 50 trees (config), this seed, all cores, balanced class weights; no tuning
        return RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=seed,
                                      n_jobs=-1, class_weight="balanced")
    from xgboost import XGBClassifier   # imported here so that the Random Forest runs without it
    # number of benign rows (label 0) in the training data
    n_neg = int((y_train == 0).sum())
    # number of attack rows (label 1) in the training data
    n_pos = int((y_train == 1).sum())
    # XGBoost with fixed, untuned settings; scale_pos_weight = benign/attack count to offset class imbalance
    return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, subsample=0.8,
                         colsample_bytree=0.8, tree_method="hist", scale_pos_weight=n_neg / n_pos,
                         random_state=seed, n_jobs=-1, eval_metric="logloss")


# computes all evaluation metrics for one model on one test set
def metrics(y, pred, score):
    # confusion matrix counts; labels=[0,1] keeps the order fixed even if a class is absent
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # recall (detection rate) = TP / (TP + FN); NaN if there are no attacks
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    # specificity = TN / (TN + FP); NaN if there are no benign rows
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    # Precision and F1 are 0 when the model predicts no attack at all (as scikit-learn's zero_division=0).
    # precision = TP / (TP + FP); 0 if nothing is predicted as attack
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    # F1 = 2TP / (2TP + FP + FN); 0 when undefined
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    # ROC-AUC from the attack probability; NaN if the test set has only one class
    auc = float(roc_auc_score(y, score)) if y.nunique() == 2 else float("nan")
    # return all metrics in one dictionary; false-positive rate = 1 - specificity
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), recall=rec, fpr=1 - spec,
                balanced_accuracy=(rec + spec) / 2, precision=prec, f1=f1,
                accuracy=(tp + tn) / (tp + tn + fp + fn), roc_auc=auc)


# runs the whole experiment
def main():
    # create the command-line parser
    parser = argparse.ArgumentParser()
    # which classifiers to run; default both
    parser.add_argument("--classifiers", nargs="*", choices=list(CLASSIFIERS), default=list(CLASSIFIERS))
    # which training seeds to run; default all five
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    # optional smoke-test sample size
    parser.add_argument("--quick", type=int, default=None, help="smoke test on this many rows per data set")
    # read the command-line arguments
    args = parser.parse_args()
    # translate the short codes to classifier names
    classifiers = [CLASSIFIERS[c] for c in args.classifiers]
    # smoke-test results go to separate *_quick files
    suffix = "_quick" if args.quick else ""

    # file written by script 22 with the consensus subsets
    consensus_path = config.STABILITY_DIR / "consensus_subsets_by_k.json"
    # refuse to run if script 22 has not produced it
    if not consensus_path.exists():
        # stop with an explanatory message
        raise SystemExit("Run 22_stability_and_consensus_4methods.py first (it writes the consensus subsets).")
    # load the consensus subsets: method key -> k -> feature list
    consensus = json.loads(consensus_path.read_text())

    # load the cleaned Wednesday data
    wed = load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # feature columns = all columns except the label
    feats = [c for c in wed.columns if c != "target"]
    # row positions of the outer development (training) set
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # row positions of the outer test set
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    # features X and 0/1 label y
    X = wed[feats]; y = wed["target"].astype("int8")
    # training data
    Xd, yd = X.iloc[dev], y.iloc[dev]
    # evaluation sets: first the Wednesday outer test set
    data = {"wednesday_outer_test": (X.iloc[tst], y.iloc[tst])}
    # add each Friday file as its own test set (never pooled)
    for name in config.FRIDAY_FILES:
        # load one cleaned Friday file
        f = load(config.PROCESSED_DIR / f"{name}_clean.parquet")
        # store its features and label under the file name
        data[name] = (f[feats], f["target"].astype("int8"))

    # only in smoke-test mode
    if args.quick:
        # random generator with fixed seed 0 so the sample is reproducible
        rng = np.random.default_rng(0)
        # helper that draws a random sample of at most --quick rows
        def sample(Xa, ya):
            # random sorted row positions, no repeats
            idx = np.sort(rng.choice(len(Xa), size=min(args.quick, len(Xa)), replace=False))
            # return the sampled features and labels
            return Xa.iloc[idx], ya.iloc[idx]
        # shrink the training data
        Xd, yd = sample(Xd, yd)
        # shrink every evaluation set in the same way
        data = {k: sample(*v) for k, v in data.items()}

    # list of (method, k, feature columns); first the full-feature reference
    conditions = [(FULL_NAME, 66, feats)]
    # then each selection method...
    for name, key in METHODS.items():
        # ...and each subset size
        for k in K_VALUES:
            # add that method's consensus top-k subset (JSON keys are strings)
            conditions.append((name, k, consensus[key][str(k)]))

    # file holding every individual run so interrupted runs can resume
    out_runs = config.EVALUATION_DIR / f"v2_evaluation_runs{suffix}.csv"
    # make sure the output folder exists
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    # resume: reload runs already saved, else start empty
    rows = pd.read_csv(out_runs).to_dict("records") if out_runs.exists() else []
    # keys of runs already finished
    finished = {(r["classifier"], r["method"], r["k"], r["seed"]) for r in rows}
    # total number of fits, a counter and start time for progress messages
    total = len(args.seeds) * len(classifiers) * len(conditions); n = 0; t0 = time.time()

    # loop over seeds
    for seed in args.seeds:
        # loop over classifiers
        for classifier in classifiers:
            # loop over feature-subset conditions
            for method, k, cols in conditions:
                # advance the progress counter
                n += 1
                # skip runs finished before an interruption
                if (classifier, method, k, seed) in finished:
                    # go to the next condition
                    continue
                # start time for this fit
                ts = time.time()
                # build the model and fit it on the development set using only this condition's columns
                model = make_model(classifier, seed, yd).fit(Xd[cols], yd)
                # evaluate on each test set separately
                for ds, (Xe, ye) in data.items():
                    # attack probability (column 1) used for ROC-AUC
                    proba = model.predict_proba(Xe[cols])[:, 1]
                    # metrics from model.predict() hard labels plus the probability
                    r = metrics(ye, model.predict(Xe[cols]), proba)   # same decision rule as the other evaluation scripts
                    # tag the result with classifier, method, k, seed and dataset
                    r.update(classifier=classifier, method=method, k=k, seed=seed, dataset=ds)
                    # keep the result
                    rows.append(r)
                # save after every model so the script can be restarted
                pd.DataFrame(rows).to_csv(out_runs, index=False)
                # progress message with timings
                print(f"[{n}/{total}] {classifier} | {method} k={k} seed={seed} done in {time.time()-ts:.0f}s "
                      f"(elapsed {(time.time()-t0)/60:.1f} min)", flush=True)

    # all runs as one table
    runs = pd.DataFrame(rows)
    # metrics that get a mean and SD across seeds
    value_cols = ["recall", "fpr", "balanced_accuracy", "roc_auc", "precision", "f1", "accuracy"]
    # aggregation spec: number of distinct seeds
    agg = {"seeds": ("seed", "nunique")}
    # for each metric...
    for c in value_cols:
        # ...add its mean and its standard deviation across seeds
        agg[f"{c}_mean"] = (c, "mean"); agg[f"{c}_sd"] = (c, "std")
    # also keep the min and max recall across seeds
    agg["recall_min"] = ("recall", "min"); agg["recall_max"] = ("recall", "max")
    # and the min and max ROC-AUC across seeds
    agg["roc_auc_min"] = ("roc_auc", "min"); agg["roc_auc_max"] = ("roc_auc", "max")
    # summarise per dataset, classifier, method and k across seeds
    summ = runs.groupby(["dataset", "classifier", "method", "k"]).agg(**agg).reset_index()
    # go through every column of the summary
    for c in summ.columns:
        # all except the grouping keys and the seed count
        if c not in ("dataset", "classifier", "method", "k", "seeds"):
            # express as percent, rounded to 3 decimals
            summ[c] = (summ[c] * 100).round(3)
    # write the summary table
    summ.to_csv(config.EVALUATION_DIR / f"v2_evaluation_summary{suffix}.csv", index=False)
    # print the key columns to the console
    print(summ[["dataset", "classifier", "method", "k", "recall_mean", "fpr_mean",
                "balanced_accuracy_mean", "roc_auc_mean"]].to_string(index=False))


# run main() only when executed as a script
if __name__ == "__main__":
    # start the experiment
    main()
