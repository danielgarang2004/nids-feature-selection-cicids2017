"""Step 35: does the uncertainty of the SELECTION step change the comparison with random subsets?

Why this script exists
  Scripts 23 and 24 evaluate ONE consensus subset per method and size, so their seed spread only reflects the
  classifier's random seed. The selection itself (20 inner splits, seeds 42-61) also varies: every inner split
  gives its own top-k subset. Here every one of those 20 per-split subsets is evaluated, so each method gets a
  distribution of results (20 subsets) that can be compared with the 10 random subsets of script 24.
  This is an exploratory, clearly labelled addition. It changes no earlier result.

Design
  Subsets      : for each inner seed 42-61, each method and each k, the top-k features of that seed's ranking.
  Classifiers  : Random Forest and XGBoost with exactly the settings of script 23, ONE model seed (2026).
  Training     : Wednesday development rows. Evaluation: Wednesday outer test and the three Friday files.
  Cache        : identical subsets give identical models (same seed), so each distinct subset is fitted once.
  Random subsets: not refitted; script 24 / 19 results with model seed 2026 are used in script 35b (analysis).

Usage
  python 35_per_split_subset_evaluation.py                  everything (saves after every model; restartable)
  python 35_per_split_subset_evaluation.py --quick 20000    smoke test, writes *_quick.csv
Output
  outputs/evaluation/per_split_runs.csv
"""
# command-line options
import argparse
# time for progress messages
import time
# numpy for loading split indices
import numpy as np
# pandas for tables
import pandas as pd
# project paths and constants
import config
# reuse the loader, model factory and metric function of script 23 so the settings cannot drift
import importlib.util
# path handling
from pathlib import Path

# load script 23 as a module (its file name starts with a digit, so a normal import is not possible)
_spec = importlib.util.spec_from_file_location("s23", Path(__file__).resolve().parent / "23_evaluate_4methods_2classifiers.py")
# create the module object
s23 = importlib.util.module_from_spec(_spec)
# execute the module body (defines functions; main() is not run because of the __main__ guard)
_spec.loader.exec_module(s23)

# the four methods and their ranking file stems
METHOD_FILES = {"Mutual Information": "mutual_information", "Permutation importance": "permutation_importance",
                "Gini importance": "gini_importance", "RFE (Random Forest)": "rfe_random_forest"}
# subset sizes, as in script 23
K_VALUES = s23.K_VALUES
# the single model seed used here
MODEL_SEED = 2026


def top_k(method_stem, seed, k):
    """Return the k best-ranked feature names of one inner split (ranks start at 1)."""
    # read the ranking written by scripts 02 and 21
    df = pd.read_csv(config.RANKINGS_DIR / f"seed_{seed}_{method_stem}.csv")
    # keep the k smallest ranks and return the names in rank order
    return df.sort_values("rank").head(k)["feature"].tolist()


def main():
    # parse options
    parser = argparse.ArgumentParser()
    # optional smoke test on a sample of rows
    parser.add_argument("--quick", type=int, default=None)
    # read the options
    args = parser.parse_args()
    # file-name suffix for the smoke test
    suffix = "_quick" if args.quick else ""
    # load Wednesday and its development/test indices exactly as script 23 does
    wed = s23.load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # feature names (all columns except the target)
    feats = [c for c in wed.columns if c != "target"]
    # outer development rows (training) and outer test rows
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # outer test rows (held-out Wednesday)
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    # feature matrix and label
    X = wed[feats]; y = wed["target"].astype("int8")
    # training data
    Xd, yd = X.iloc[dev], y.iloc[dev]
    # evaluation sets: Wednesday outer test and the three Friday files, never pooled
    data = {"wednesday_outer_test": (X.iloc[tst], y.iloc[tst])}
    # load each of the three Friday files
    for name in config.FRIDAY_FILES:
        # read the cleaned Friday file
        f = s23.load(config.PROCESSED_DIR / f"{name}_clean.parquet")
        # keep the features and the 0/1 target
        data[name] = (f[feats], f["target"].astype("int8"))
    # optional smoke test: sample rows
    if args.quick:
        # fixed generator so the smoke-test sample is reproducible
        rng = np.random.default_rng(0)
        def sample(Xa, ya):
            # random row positions, sorted to keep the original order
            idx = np.sort(rng.choice(len(Xa), size=min(args.quick, len(Xa)), replace=False))
            # return the sampled features and labels
            return Xa.iloc[idx], ya.iloc[idx]
        # sample the training rows
        Xd, yd = sample(Xd, yd)
        # sample every evaluation set
        data = {k: sample(*v) for k, v in data.items()}
    # output file and resume support
    out = config.EVALUATION_DIR / f"per_split_runs{suffix}.csv"
    # one row per fitted model and data set (resume file)
    models_file = out.with_name(out.stem + "_models.csv")
    # models fitted in an earlier run, if any
    rows = pd.read_csv(models_file).to_dict("records") if models_file.exists() else []
    # distinct fits already done: (classifier, frozenset of features) -> list of metric dicts per dataset
    cache = {}
    # rebuild the cache of finished models from the saved rows
    for r in rows:
        # key = (classifier, subset); value = results per data set
        cache.setdefault((r["classifier"], r["subset_key"]), {})[r["dataset"]] = r
    # work list: every (classifier, method, k, inner seed)
    jobs = [(c, m, k, s) for c in s23.CLASSIFIERS.values() for m in METHOD_FILES for k in K_VALUES for s in config.SEEDS]
    # start time for progress messages
    t0 = time.time()
    # go through the jobs
    for n, (classifier, method, k, inner) in enumerate(jobs, 1):
        # features chosen by this inner split
        cols = top_k(METHOD_FILES[method], inner, k)
        # order-free key, so the same set found by two splits is fitted once
        key = "|".join(sorted(cols))
        # was this subset already fitted for this classifier?
        if (classifier, key) not in cache:
            # start time of this fit
            ts = time.time()
            # fit with the same settings as script 23
            model = s23.make_model(classifier, MODEL_SEED, yd).fit(Xd[cols], yd)
            # open an empty result slot for this classifier and subset
            cache[(classifier, key)] = {}
            # evaluate on every data set with the same decision rule (predict)
            for ds, (Xe, ye) in data.items():
                # attack probability for the ROC-AUC
                proba = model.predict_proba(Xe[cols])[:, 1]
                # confusion counts and metrics with the thesis decision rule predict()
                r = s23.metrics(ye, model.predict(Xe[cols]), proba)
                # label the row so it can be looked up later
                r.update(classifier=classifier, subset_key=key, dataset=ds, model_seed=MODEL_SEED)
                # store the result in the cache
                cache[(classifier, key)][ds] = r
                # keep the row for the resume file
                rows.append(r)
            # save after every new model so the script can be restarted
            pd.DataFrame(rows).to_csv(models_file, index=False)
            # progress message with the time of this fit
            print(f"[{n}/{len(jobs)}] new fit {classifier} {method} k={k} inner={inner} "
                  f"({time.time()-ts:.0f}s, elapsed {(time.time()-t0)/60:.1f} min)", flush=True)
    # expand: one row per (classifier, method, k, inner seed, dataset), pointing at the cached model result
    full = []
    # go through the jobs again in the original order
    for classifier, method, k, inner in jobs:
        # order-free key of this job's subset
        key = "|".join(sorted(top_k(METHOD_FILES[method], inner, k)))
        # results of the cached model for each data set
        for ds, r in cache[(classifier, key)].items():
            # copy the result and add this job's labels
            d = dict(r); d.update(method=method, k=k, inner_seed=inner)
            # keep the expanded row
            full.append(d)
    # write the final table
    pd.DataFrame(full).drop(columns=["subset_key"]).to_csv(out, index=False)
    # report where the final table was written
    print("written", out, len(full), "rows")


# run only when executed as a script
if __name__ == "__main__":
    # run the script
    main()
