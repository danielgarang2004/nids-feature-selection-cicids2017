"""Random-subset baseline for XGBoost, and the comparison for both classifiers.

Part 1: XGBoost on the SAME random subsets that script 19 drew for the Random Forest
  (outputs/evaluation/random_subset_baseline_subsets.json: 7 sizes x 10 draws), with the
  same five seeds 2026-2030 and the same XGBoost settings as script 23.  Evaluated on
  the Wednesday outer test set and Friday DDoS (the two sets used in script 19).
  Expect 7 * 10 * 5 = 350 XGBoost fits.  Runs are SAVED AFTER EVERY MODEL.

Part 2: for each classifier and each of the four selection methods, the position of
  the method's seed-averaged result inside the spread of the ten random draws
  (each draw averaged over the five seeds).  Percentile = 100 * share of random draws
  at or below the method's value; with ten draws it moves in steps of 10, so 100
  means "at or above the best of ten random draws", not a p-value.
  Compared quantities: Wednesday balanced accuracy, Friday DDoS recall, Friday DDoS
  ROC-AUC.  Random Forest random draws come from random_subset_baseline_runs.csv
  (script 19); method values come from v2_evaluation_runs.csv (script 23).

Usage
  python 24_random_baseline_xgboost_and_comparison.py
  python 24_random_baseline_xgboost_and_comparison.py --skip-fits    comparison only
  python 24_random_baseline_xgboost_and_comparison.py --quick 20000 --max-draws 2 --k 5 10   smoke test

Outputs
  outputs/evaluation/v2_random_baseline_xgboost_runs.csv
  outputs/evaluation/v2_random_baseline_comparison.csv
"""
# command-line options
import argparse
# importlib.util lets this script load script 23 as a module
import importlib.util
# json to read the saved random subsets
import json
# time for progress messages only
import time

# numpy for indices, sampling and array maths
import numpy as np
# pandas for tables
import pandas as pd

# project paths and constants
import config

# the same five seeds as scripts 19 and 23
RF_SEEDS = [2026, 2027, 2028, 2029, 2030]
# the (test set, metric) pairs compared: Wednesday balanced accuracy, Friday DDoS recall, Friday DDoS ROC-AUC
COMPARISONS = [("wednesday_outer_test", "balanced_accuracy"),
               ("friday_ddos", "recall"),
               ("friday_ddos", "roc_auc")]


# loads script 23 as a module (the function name says 26 but the file loaded is script 23)
def _load_script26():
    """Reuse make_model, metrics and load from script 23 so the settings cannot drift apart."""
    # location of script 23 inside the project's scripts folder
    path = config.PROJECT_ROOT / "scripts" / "23_evaluate_4methods_2classifiers.py"
    # describe how to import that file under the module name eval23
    spec = importlib.util.spec_from_file_location("eval23", path)
    # create an empty module from that description
    module = importlib.util.module_from_spec(spec)
    # run script 23's code so its functions and constants become available
    spec.loader.exec_module(module)
    # return the module
    return module


# runs part 1 (XGBoost fits) and part 2 (comparison)
def main():
    # create the command-line parser
    parser = argparse.ArgumentParser()
    # flag: skip the fits and only build the comparison
    parser.add_argument("--skip-fits", action="store_true", help="only build the comparison table")
    # optional smoke-test sample size
    parser.add_argument("--quick", type=int, default=None, help="smoke test: rows per data set")
    # optional limit on the number of random draws used
    parser.add_argument("--max-draws", type=int, default=None)
    # optional list of subset sizes to use
    parser.add_argument("--k", type=int, nargs="*", default=None)
    # read the command-line arguments
    args = parser.parse_args()
    # script 23 as a module: reuse its load, make_model, metrics so settings cannot drift
    s23 = _load_script26()
    # smoke-test results go to separate *_quick files
    suffix = "_quick" if args.quick else ""

    # file with the random subsets drawn by script 19
    subsets_path = config.EVALUATION_DIR / "random_subset_baseline_subsets.json"
    # dictionary key like k10_draw3 -> list of feature names
    subsets = json.loads(subsets_path.read_text())      # keys like "k10_draw3"
    # output file with every XGBoost run on random subsets
    out_runs = config.EVALUATION_DIR / f"v2_random_baseline_xgboost_runs{suffix}.csv"

    # part 1 is skipped with --skip-fits
    if not args.skip_fits:
        # load the cleaned Wednesday data
        wed = s23.load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
        # feature columns = all except the label
        feats = [c for c in wed.columns if c != "target"]
        # row positions of the outer development (training) set
        dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
        # row positions of the outer test set
        tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
        # features X and 0/1 label y
        X = wed[feats]; y = wed["target"].astype("int8")
        # training data
        Xd, yd = X.iloc[dev], y.iloc[dev]
        # load the cleaned Friday DDoS data
        ddos = s23.load(config.PROCESSED_DIR / "friday_ddos_clean.parquet")
        # the two evaluation sets: Wednesday outer test and Friday DDoS
        data = {"wednesday_outer_test": (X.iloc[tst], y.iloc[tst]),
                "friday_ddos": (ddos[feats], ddos["target"].astype("int8"))}
        # smoke-test mode only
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
            # shrink the evaluation sets in the same way
            data = {k: sample(*v) for k, v in data.items()}

        # list of (k, draw, columns) jobs to run
        todo = []
        # go through every saved random subset
        for key, cols in subsets.items():
            # parse k and the draw number out of the key text, e.g. k10_draw3
            k = int(key.split("_")[0][1:]); draw = int(key.split("_")[1][4:])
            # if a list of k values was requested and this k is not in it...
            if args.k and k not in args.k:
                # ...skip this subset
                continue
            # if a maximum number of draws was set and this draw number is beyond it...
            if args.max_draws is not None and draw >= args.max_draws:
                # ...skip this subset
                continue
            # add the job to the list
            todo.append((k, draw, cols))
        # resume: reload runs already saved, else start empty
        rows = pd.read_csv(out_runs).to_dict("records") if out_runs.exists() else []
        # keys of runs already finished
        finished = {(r["k"], r["draw"], r["seed"]) for r in rows}
        # total fits, a counter and a start time for progress messages
        total = len(todo) * len(RF_SEEDS); n = 0; t0 = time.time()
        # loop over the random subsets
        for k, draw, cols in todo:
            # loop over the five seeds
            for seed in RF_SEEDS:
                # advance the progress counter
                n += 1
                # skip runs finished before an interruption
                if (k, draw, seed) in finished:
                    # go to the next seed
                    continue
                # start time for this fit
                ts = time.time()
                # build the XGBoost model (settings from script 23) and fit it on the development set using this random subset's columns
                model = s23.make_model("XGBoost", seed, yd).fit(Xd[cols], yd)
                # evaluate on each test set separately
                for ds, (Xe, ye) in data.items():
                    # attack probability (column 1) for ROC-AUC
                    proba = model.predict_proba(Xe[cols])[:, 1]
                    # metrics from hard predictions and the probability
                    r = s23.metrics(ye, model.predict(Xe[cols]), proba)   # same decision rule as script 23
                    # tag the result with classifier, k, draw, seed and dataset
                    r.update(classifier="XGBoost", k=k, draw=draw, seed=seed, dataset=ds)
                    # keep the result
                    rows.append(r)
                # save after every model so the script can be restarted
                pd.DataFrame(rows).to_csv(out_runs, index=False)
                # progress message with timings
                print(f"[{n}/{total}] XGBoost k={k} draw={draw} seed={seed} done in {time.time()-ts:.0f}s "
                      f"(elapsed {(time.time()-t0)/60:.1f} min)", flush=True)

    # ---- Part 2: comparison ------------------------------------------------------------
    # frames holding random-subset runs of both classifiers
    random_frames = []
    # file with the Random Forest random-subset runs from script 19
    rf_path = config.EVALUATION_DIR / "random_subset_baseline_runs.csv"
    # use it if it exists
    if rf_path.exists():
        # load it and rename rf_seed to seed so the column matches the XGBoost runs
        rf = pd.read_csv(rf_path).rename(columns={"rf_seed": "seed"})
        # label these runs as Random Forest and keep them
        random_frames.append(rf.assign(classifier="Random Forest"))
    # if XGBoost random-subset runs exist...
    if out_runs.exists():
        # ...add them
        random_frames.append(pd.read_csv(out_runs))
    # file with the four methods' runs from script 23
    method_path = config.EVALUATION_DIR / f"v2_evaluation_runs{suffix}.csv"
    # if there are no random runs or no method runs...
    if not random_frames or not method_path.exists():
        # ...tell the user what is missing
        print("Comparison skipped: need the random-subset runs and v2_evaluation_runs.csv.")
        # and stop without a comparison
        return
    # all random-subset runs in one table
    random_runs = pd.concat(random_frames, ignore_index=True)
    # load the selection-method runs
    method_runs = pd.read_csv(method_path)
    # drop the full-feature reference rows; only the four selection methods are compared
    method_runs = method_runs[method_runs.method != s23.FULL_NAME]

    # list of comparison rows
    out = []
    # classifiers present in both random and method runs
    for classifier in sorted(set(random_runs.classifier) & set(method_runs.classifier)):
        # each (test set, metric) pair to compare
        for ds, col in COMPARISONS:
            # each subset size present in the random runs
            for k in sorted(random_runs.k.unique()):
                # random runs for this classifier, test set and k
                sub = random_runs[(random_runs.classifier == classifier) & (random_runs.dataset == ds)
                                  & (random_runs.k == k)]
                # nothing to compare for this combination
                if sub.empty:
                    # go to the next k
                    continue
                # for each random draw, the metric averaged over the seeds; gives one value per draw
                rnd = sub.groupby("draw")[col].mean().to_numpy()
                # start the output row with the spread (min, mean, max in percent) of the random draws
                row = dict(classifier=classifier, dataset=ds, metric=col, k=int(k), draws=len(rnd),
                           random_min=100 * rnd.min(), random_mean=100 * rnd.mean(), random_max=100 * rnd.max())
                # now add each selection method
                for method in s23.METHODS:
                    # that method's runs for this classifier, test set and k
                    sel = method_runs[(method_runs.classifier == classifier) & (method_runs.dataset == ds)
                                      & (method_runs.method == method) & (method_runs.k == k)]
                    # skip methods with no runs here
                    if sel.empty:
                        # go to the next method
                        continue
                    # the method's metric averaged over seeds
                    v = sel[col].mean()
                    # store it in percent
                    row[f"{method} mean"] = 100 * v
                    # percentile = percent of random draws at or below the method's value (steps of 10 with ten draws)
                    row[f"{method} percentile"] = 100 * float((rnd <= v).mean())
                # add the finished row
                out.append(row)
    # table of all comparisons, rounded to 3 decimals
    comp = pd.DataFrame(out).round(3)
    # save the comparison table
    comp.to_csv(config.EVALUATION_DIR / f"v2_random_baseline_comparison{suffix}.csv", index=False)
    # print it to the console
    print(comp.to_string(index=False))


# run main() only when executed as a script
if __name__ == "__main__":
    # start the job
    main()
