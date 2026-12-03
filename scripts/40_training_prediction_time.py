"""Step 40: Training and prediction time of the full feature set and of the selected subsets (exploratory).

Feature selection is usually motivated by lower cost.  The main experiments do not measure cost, so this script
measures how long the two classifiers take to train and to predict with all 66 features and with the consensus
subsets of the four methods at every size of the main experiments (k = 5, 10, 15, 20, 30, 40 and 50).  Nothing here changes an earlier result.

Method
  * Models and settings are those of script 23 (the fixed settings of the main experiments), with n_jobs = 1 so
    that the time does not depend on how many cores the machine has.
  * Training: fit on the Wednesday development rows (all rows of the selected columns).
  * Prediction: predict() on the Wednesday outer test set (the same rows for every model).
  * The time is measured with time.perf_counter around fit() and around predict() only; the selection of
    features is not included (it is a one-off cost, not examined here).
  * Each condition is repeated --repeats times (model seeds 2026, 2027, ...), after one untimed warm-up fit on a
    small sample so that library start-up is not counted.
  * Times depend on the machine, so they are indicative; they are meant for comparing the sizes with each other
    on the same machine, not for comparing with other studies.

Usage (project root):  python scripts/40_training_prediction_time.py   [--k 5 10 15 20 30 40 50] [--repeats 3] [--quick 20000]
Expect about 1 to 1.5 hours with the full data (2 classifiers x 29 conditions x 3 repeats = 174 fits, one thread).
Output: outputs/evaluation/timing_runs.csv     (one row per fit)
        outputs/evaluation/timing_summary.csv  (median over methods and repeats, with the ratio to the full set)
Saves after every model and skips models that are already saved, so an interrupted run can be restarted.
Requires xgboost for the XGBoost part.
"""
# argparse reads the command-line options.
import argparse
# importlib loads script 23, whose file name starts with a number.
import importlib
# json reads the saved consensus subsets.
import json
# platform and os record the machine in the output so that the times can be interpreted later.
import os
import platform
# time measures the run time with a high-resolution clock.
import time

# numpy handles arrays.
import numpy as np
# pandas holds the tables.
import pandas as pd

# Shared paths and settings.
import config
# Script 23 gives the loader, the model construction, the method names and the seeds.
s23 = importlib.import_module("23_evaluate_4methods_2classifiers")


# Builds the classifier of script 23 and limits it to one thread.
def make_single_thread(classifier, seed, y_train):
    # The model with the fixed settings of the main experiments.
    model = s23.make_model(classifier, seed, y_train)
    # One thread, so that the time does not depend on the number of cores.
    model.set_params(n_jobs=1)
    return model


# Runs the measurements.
def main():
    # Command-line options.
    ap = argparse.ArgumentParser()
    # Subset sizes to time (all sizes of the main experiments by default).
    ap.add_argument("--k", type=int, nargs="*", default=s23.K_VALUES)
    # Number of repeats per condition (model seeds 2026, 2027, ...).
    ap.add_argument("--repeats", type=int, default=3)
    # Smoke test on a sample of this many rows per data set.
    ap.add_argument("--quick", type=int, default=None)
    # Parse the options.
    args = ap.parse_args()
    # Smoke-test results go to separate files.
    suffix = "_quick" if args.quick else ""
    # Output paths.
    ev = config.EVALUATION_DIR
    runs_path = ev / f"timing_runs{suffix}.csv"

    # Saved consensus subsets of script 22.
    consensus = json.loads((config.STABILITY_DIR / "consensus_subsets_by_k.json").read_text())
    # Wednesday data with the development and test rows of the outer split.
    wed = s23.load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    feats = [c for c in wed.columns if c != "target"]
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    X, y = wed[feats], wed["target"].astype("int8")
    Xd, yd, Xt = X.iloc[dev], y.iloc[dev], X.iloc[tst]
    # Smoke test: small random samples.
    if args.quick:
        rng = np.random.default_rng(0)
        i = np.sort(rng.choice(len(Xd), size=min(args.quick, len(Xd)), replace=False)); Xd, yd = Xd.iloc[i], yd.iloc[i]
        j = np.sort(rng.choice(len(Xt), size=min(args.quick, len(Xt)), replace=False)); Xt = Xt.iloc[j]

    # Conditions: the full set and each method at each size.
    conds = [(s23.FULL_NAME, len(feats), feats)]
    for name, key in s23.METHODS.items():
        for k in args.k:
            conds.append((name, k, consensus[key][str(k)]))

    # Rows saved so far; finished fits are skipped.
    rows = pd.read_csv(runs_path).to_dict("records") if runs_path.exists() else []
    done = {(r["classifier"], r["method"], int(r["k"]), int(r["seed"])) for r in rows}
    # The machine, saved with every row.
    machine = f"{platform.platform()} | {platform.processor() or platform.machine()} | {os.cpu_count()} cores"

    # Each classifier.
    for clf in s23.CLASSIFIERS.values():
        # One untimed warm-up fit on a small sample, so that library start-up is not counted.
        small = np.arange(min(2000, len(Xd)))
        make_single_thread(clf, 0, yd.iloc[small]).fit(Xd.iloc[small][feats], yd.iloc[small]).predict(Xt.iloc[:100][feats])
        # Each condition and repeat.
        for method, k, cols in conds:
            for seed in s23.SEEDS[:args.repeats]:
                if (clf, method, k, seed) in done:
                    continue
                # Build the model, then time fit() and predict() separately.
                model = make_single_thread(clf, seed, yd)
                t0 = time.perf_counter(); model.fit(Xd[cols], yd); t_fit = time.perf_counter() - t0
                t0 = time.perf_counter(); model.predict(Xt[cols]); t_pred = time.perf_counter() - t0
                # Keep the row and save after every model.
                rows.append(dict(classifier=clf, method=method, k=k, seed=seed, fit_seconds=t_fit, predict_seconds=t_pred,
                                 predict_ms_per_1000_flows=1000 * t_pred / len(Xt) * 1000, train_rows=len(Xd),
                                 test_rows=len(Xt), machine=machine))
                pd.DataFrame(rows).to_csv(runs_path, index=False)
                print(f"{clf:13s} {method[:22]:22s} k={k:<3d} seed={seed}  fit {t_fit:7.1f}s  predict {t_pred:6.2f}s", flush=True)

    # Summary: median over methods and repeats at each size, and the ratio to the full set.
    runs = pd.DataFrame(rows)
    summ = runs.groupby(["classifier", "k"])[["fit_seconds", "predict_seconds"]].median().round(2).reset_index()
    # Ratio of each size to the full set of the same classifier.
    full = summ[summ.k == len(feats)].set_index("classifier")
    summ["fit_ratio_to_full"] = [round(r.fit_seconds / full.loc[r.classifier, "fit_seconds"], 2) for r in summ.itertuples()]
    summ["predict_ratio_to_full"] = [round(r.predict_seconds / full.loc[r.classifier, "predict_seconds"], 2) for r in summ.itertuples()]
    summ.to_csv(ev / f"timing_summary{suffix}.csv", index=False)
    print(summ.to_string(index=False))


# Run main() when the script is started directly.
if __name__ == "__main__":
    main()
