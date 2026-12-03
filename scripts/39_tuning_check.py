"""Step 39: Does tuning the classifiers change the conclusions?  (exploratory check, decided after the audit)

The main experiments use fixed, untuned classifiers (script 23: Random Forest with 50 trees, XGBoost with fixed
settings).  A reviewer can object that the results, for example the seed-dependent XGBoost cells at k = 20 on Friday
DDoS, are an effect of those settings.  This script tunes BOTH classifiers in the same way and repeats the key
comparison with the tuned settings, so that neither classifier is favoured.  Nothing here changes an earlier result.

Stage 1, tuning (Wednesday development rows only, identical protocol for both classifiers):
  * The development rows are split once into 80% fit and 20% validation (stratified, seed TUNE_SEED).
  * All 66 features are used, so that the settings do not depend on any selection method.
  * Each classifier is fitted on a fixed grid of 18 settings (3 x 3 x 2):
      Random Forest : n_estimators {50, 100, 200} x max_depth {10, 20, None} x min_samples_leaf {1, 5}
      XGBoost       : max_depth {3, 6, 9} x learning_rate {0.05, 0.1, 0.3} x n_estimators {100, 300}
    The settings that are not tuned stay as in script 23 (class_weight='balanced' for the forest; subsample 0.8,
    colsample_bytree 0.8, tree_method 'hist' and scale_pos_weight for XGBoost).
  * The setting with the lowest validation log loss is chosen for each classifier (log loss, because balanced
    accuracy is at ceiling).
  * The Wednesday outer test set and the Friday files are NEVER used to choose a setting.
  * The feature rankings of the selection methods are NOT recomputed: they were made with the untuned forest.

Stage 2, evaluation (as in scripts 23 and 38, with the tuned settings):
  * Conditions: the full set, the consensus subsets of the four methods at k = 10 and 20 and the ten random subsets
    at each of those sizes; model seeds 2026 to 2030; trained on the development rows.
  * Scored on the Wednesday outer test set and on the Friday DDoS file (whole file, flows with backward packets
    and one-way flows).

Usage (project root):  python scripts/39_tuning_check.py   [--k 10 20] [--classifiers rf xgb] [--quick 20000]
Output: outputs/evaluation/tuning_grid.csv      (validation result of every setting, both classifiers)
        outputs/evaluation/tuned_settings.json  (the chosen setting of each classifier)
        outputs/evaluation/tuned_runs.csv       (one row per model)
        outputs/evaluation/tuned_summary.csv    (tuned results next to the untuned ones of script 23)
Saves after every model and skips models that are already saved, so an interrupted run can be restarted.
Requires xgboost for the XGBoost part.
"""
# argparse reads the command-line options.
import argparse
# importlib loads scripts whose file names start with a number.
import importlib
# itertools builds the grids of settings.
import itertools
# json reads the saved subsets and writes the chosen settings.
import json
# time measures run time for progress messages.
import time

# numpy handles arrays.
import numpy as np
# pandas holds the tables.
import pandas as pd
# The Random Forest class used by script 23.
from sklearn.ensemble import RandomForestClassifier
# log_loss scores the validation predictions; train_test_split makes the one tuning split.
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

# Shared paths and settings.
import config
# Script 23 gives the loader, the metrics, the method names and the seeds; script 38 gives the group rates.
s23 = importlib.import_module("23_evaluate_4methods_2classifiers")
s38 = importlib.import_module("38_friday_ddos_two_way_split")

# Seed of the single tuning split (fixed here, before any result is seen).
TUNE_SEED = 2026
# The same-sized grid (18 settings) for each classifier.
GRIDS = {
    "Random Forest": {"n_estimators": [50, 100, 200], "max_depth": [10, 20, None], "min_samples_leaf": [1, 5]},
    "XGBoost": {"max_depth": [3, 6, 9], "learning_rate": [0.05, 0.1, 0.3], "n_estimators": [100, 300]},
}
# The Friday file that is scored.
FRIDAY = "friday_ddos"
# The column that counts backward packets.
BWD = "Total Backward Packets"


# Builds a classifier with the fixed settings of script 23 plus the tuned ones.
def make_model(classifier, params, seed, y_train):
    # Random Forest: balanced class weights as in script 23.
    if classifier == "Random Forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, class_weight="balanced", **params)
    # Imported here so that the Random Forest part runs without xgboost.
    from xgboost import XGBClassifier
    # Benign and attack counts of the training data give scale_pos_weight.
    n_neg = int((y_train == 0).sum()); n_pos = int((y_train == 1).sum())
    # The fixed settings of script 23 plus the tuned ones.
    return XGBClassifier(subsample=0.8, colsample_bytree=0.8, tree_method="hist", scale_pos_weight=n_neg / n_pos,
                         random_state=seed, n_jobs=-1, eval_metric="logloss", **params)


# Stage 1 for one classifier: fits every setting on the fit part; returns the result rows and the best setting.
def tune(classifier, Xd, yd):
    # One stratified split of the development rows (the same split for both classifiers).
    Xf, Xv, yf, yv = train_test_split(Xd, yd, test_size=0.20, stratify=yd, random_state=TUNE_SEED)
    # Names and value lists of the grid.
    names = list(GRIDS[classifier]); rows = []
    # Every combination of the grid.
    for values in itertools.product(*GRIDS[classifier].values()):
        # The setting as a dictionary.
        params = dict(zip(names, values))
        # Fit on the fit part with the first model seed.
        t0 = time.time()
        model = make_model(classifier, params, s23.SEEDS[0], yf).fit(Xf, yf)
        # Validation log loss from the attack probability, and validation balanced accuracy for information.
        prob = model.predict_proba(Xv)[:, 1]
        m = s23.metrics(yv, model.predict(Xv), prob)
        # Keep the result (None is written as the text "None" so that it can be read back).
        rows.append(dict(classifier=classifier, **{k: str(v) for k, v in params.items()},
                         val_log_loss=float(log_loss(yv, prob, labels=[0, 1])),
                         val_balanced_accuracy=m["balanced_accuracy"], fit_seconds=round(time.time() - t0, 1)))
        # Progress message.
        print("grid", classifier, params, "log loss %.5f" % rows[-1]["val_log_loss"], flush=True)
    # The best setting is the one with the lowest validation log loss; it is rebuilt from the grid values.
    best_i = int(np.argmin([r["val_log_loss"] for r in rows]))
    best = dict(zip(names, list(itertools.product(*GRIDS[classifier].values()))[best_i]))
    return rows, best


# Runs both stages.
def main():
    # Command-line options.
    ap = argparse.ArgumentParser()
    # Subset sizes to evaluate.
    ap.add_argument("--k", type=int, nargs="*", default=[10, 20])
    # Classifiers (short codes of script 23); both are tuned and evaluated in the same way.
    ap.add_argument("--classifiers", nargs="*", choices=list(s23.CLASSIFIERS), default=list(s23.CLASSIFIERS))
    # Smoke test on a sample of this many rows per data set.
    ap.add_argument("--quick", type=int, default=None)
    # Parse the options.
    args = ap.parse_args()
    # Classifier names and the suffix for smoke-test files.
    classifiers = [s23.CLASSIFIERS[c] for c in args.classifiers]
    suffix = "_quick" if args.quick else ""
    # Output paths.
    ev = config.EVALUATION_DIR
    grid_path, runs_path = ev / f"tuning_grid{suffix}.csv", ev / f"tuned_runs{suffix}.csv"
    best_path = ev / f"tuned_settings{suffix}.json"

    # Saved subsets of scripts 22 and 19.
    consensus = json.loads((config.STABILITY_DIR / "consensus_subsets_by_k.json").read_text())
    randoms = json.loads((ev / "random_subset_baseline_subsets.json").read_text())
    # Wednesday data, development and test rows.
    wed = s23.load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    feats = [c for c in wed.columns if c != "target"]
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    X, y = wed[feats], wed["target"].astype("int8")
    Xd, yd, Xt, yt = X.iloc[dev], y.iloc[dev], X.iloc[tst], y.iloc[tst]
    # The Friday DDoS file.
    fri = s23.load(config.PROCESSED_DIR / f"{FRIDAY}_clean.parquet")
    Xf, yf = fri[feats], fri["target"].astype("int8")
    # Smoke test: small random samples.
    if args.quick:
        rng = np.random.default_rng(0)
        def sample(Xa, ya):
            i = np.sort(rng.choice(len(Xa), size=min(args.quick, len(Xa)), replace=False)); return Xa.iloc[i], ya.iloc[i]
        Xd, yd = sample(Xd, yd); Xt, yt = sample(Xt, yt); Xf, yf = sample(Xf, yf)

    # Stage 1: settings already found are read back, so a restart never changes them.
    best = json.loads(best_path.read_text()) if best_path.exists() else {}
    grid_rows = pd.read_csv(grid_path).to_dict("records") if grid_path.exists() else []
    # Tune each classifier that has no saved setting.
    for clf in classifiers:
        if clf not in best:
            rows, best[clf] = tune(clf, Xd, yd)
            grid_rows += rows
            # Save the grid and the chosen settings at once.
            pd.DataFrame(grid_rows).to_csv(grid_path, index=False); best_path.write_text(json.dumps(best))
        print("chosen setting", clf, best[clf], flush=True)

    # Group masks and label array for Friday.
    two = (Xf[BWD] > 0).to_numpy(); one = ~two; yfv = yf.to_numpy()
    # Conditions: (method, k, draw, features).
    conds = [(s23.FULL_NAME, len(feats), 0, feats)]
    for name, key in s23.METHODS.items():
        for k in args.k:
            conds.append((name, k, 0, consensus[key][str(k)]))
    for k in args.k:
        for d in range(10):
            conds.append(("Random subset", k, d, randoms[f"k{k}_draw{d}"]))

    # Rows saved so far; finished models are skipped.
    rows = pd.read_csv(runs_path).to_dict("records") if runs_path.exists() else []
    done = {(r["classifier"], r["method"], int(r["k"]), int(r["draw"]), int(r["seed"])) for r in rows}
    t0 = time.time()
    # Stage 2: every classifier, condition and seed.
    for clf in classifiers:
        for method, k, d, cols in conds:
            for seed in s23.SEEDS:
                if (clf, method, k, d, seed) in done:
                    continue
                # Train on the development rows with the tuned setting.
                model = make_model(clf, best[clf], seed, yd).fit(Xd[cols], yd)
                row = dict(classifier=clf, method=method, k=k, draw=d, seed=seed)
                # Wednesday outer test set.
                mw = s23.metrics(yt, model.predict(Xt[cols]), model.predict_proba(Xt[cols])[:, 1])
                row.update(wed_balanced_accuracy=mw["balanced_accuracy"], wed_recall=mw["recall"], wed_fpr=mw["fpr"])
                # Friday DDoS: whole file, flows with backward packets and one-way flows.
                pf = model.predict(Xf[cols])
                mf = s23.metrics(yf, pf, model.predict_proba(Xf[cols])[:, 1])
                row.update(fri_recall=mf["recall"], fri_fpr=mf["fpr"], fri_roc_auc=mf["roc_auc"])
                for tag, mask in (("two", two), ("one", one)):
                    g = s38.group_rates(yfv, pf, mask)
                    row[f"fri_{tag}_recall"], row[f"fri_{tag}_fpr"] = g["recall"], g["fpr"]
                # Keep the row and save after every model.
                rows.append(row); pd.DataFrame(rows).to_csv(runs_path, index=False)
                print(f"{clf:13s} {method[:22]:22s} k={k:<3d} draw={d} seed={seed}  {time.time() - t0:7.0f}s", flush=True)

    # Summary: seed average first, then mean (and range over draws for random subsets) in percent.
    runs = pd.DataFrame(rows)
    cols_m = ["wed_balanced_accuracy", "fri_recall", "fri_fpr", "fri_two_recall", "fri_one_recall"]
    seedavg = runs.groupby(["classifier", "method", "k", "draw"])[cols_m].mean()
    summ = seedavg.groupby(["classifier", "method", "k"]).agg(["mean", "min", "max"]).mul(100).round(2)
    summ.columns = ["tuned_" + "_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    # Untuned results of script 23 for the same classifiers, methods and sizes (not for random subsets).
    ref_path = ev / "v2_evaluation_runs.csv"
    if ref_path.exists() and not args.quick:
        ref = pd.read_csv(ref_path)
        # Untuned Wednesday test balanced accuracy and Friday DDoS recall, seed-averaged.
        wedr = ref[ref.dataset == "wednesday_outer_test"].groupby(["classifier", "method", "k"]).balanced_accuracy.mean().mul(100).round(2).rename("untuned_wed_balanced_accuracy")
        frir = ref[ref.dataset == FRIDAY].groupby(["classifier", "method", "k"]).recall.mean().mul(100).round(2).rename("untuned_fri_recall")
        summ = summ.merge(wedr.reset_index(), on=["classifier", "method", "k"], how="left").merge(frir.reset_index(), on=["classifier", "method", "k"], how="left")
    summ.to_csv(ev / f"tuned_summary{suffix}.csv", index=False)
    print(summ[["classifier", "method", "k", "tuned_wed_balanced_accuracy_mean", "tuned_fri_recall_mean", "tuned_fri_two_recall_mean"]].to_string())


# Run main() when the script is started directly.
if __name__ == "__main__":
    main()
