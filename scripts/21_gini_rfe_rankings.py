"""Gini-importance (embedded) and RFE (wrapper) rankings for the 20 inner splits.

Adds two selection methods to the mutual-information (filter) and permutation-
importance rankings produced by 02_run_20_seeds.py.  Everything that defines the
split is reused unchanged:

  * the fixed outer development rows (outputs/splits/outer_development_indices.npy),
  * the same inner split for each seed (stratified, test_size = INNER_VALIDATION_SIZE,
    random_state = seed), so every method sees exactly the same fitting rows,
  * the same selector forest as script 02 (Random Forest, 50 trees, random_state =
    seed, class_weight='balanced').

Methods
-------
gini_importance (embedded)
    Impurity (mean decrease in impurity) importance of the selector forest fitted
    on the inner fitting rows with all features.  This is the same forest whose
    permutation importance script 02 measures, so the two methods differ only in
    how the importance is computed.

rfe_random_forest (wrapper-style recursive feature elimination)
    The forest is refitted repeatedly.  After every fit the least important
    features (by Gini importance of that fit) are removed, following a fixed
    schedule that lands exactly on every subset size used in the thesis
    (50, 40, 30, 20, 15, 10, 5).  The features removed in the same round are
    ordered by their importance in that fit.  The final ranking lists the five
    survivors first (by importance), then the features removed in the last round,
    and so on back to the first round.  Only the inner fitting rows are used, not
    the inner validation rows.  Note: as in scikit-learn's RFE, the criterion for
    removal is the importance of the refitted model, not a validation score.

Output (same layout as script 02, one file per seed and method)
  outputs/rankings/seed_<seed>_gini_importance.csv      seed, feature, score, rank
  outputs/rankings/seed_<seed>_rfe_random_forest.csv    seed, feature, score, rank, removed_in_round

Finished seeds are skipped, so the script can be stopped and restarted.

Usage
  python 21_gini_rfe_rankings.py                  all 20 seeds
  python 21_gini_rfe_rankings.py --seeds 42       timing pilot on one seed
  python 21_gini_rfe_rankings.py --quick 20000    smoke test on a 20,000-row sample;
                                                  writes to outputs/rankings_quick/
"""
# command-line option parsing
import argparse
# json is used to write the run metadata file
import json
# time is used only for progress messages
import time

# numpy for index arrays and ranks
import numpy as np
# pandas for tables
import pandas as pd
# Random Forest is the selector model whose importances are ranked
from sklearn.ensemble import RandomForestClassifier
# used to recreate the same stratified inner split as script 02
from sklearn.model_selection import train_test_split

# project paths and constants
import config

# Sizes at which the elimination pauses.  The first entry is replaced by the number
# of candidate features (66).  Every subset size of the thesis is on the list.
# RFE stops at these feature counts; each stop is one elimination round
RFE_SCHEDULE = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
# subset sizes used in the thesis; the schedule must contain all of them
THESIS_K_VALUES = [5, 10, 15, 20, 30, 40, 50]


# loads the cleaned Wednesday data (parquet preferred, gzipped CSV as fallback)
def load_cleaned_wednesday():
    # preferred cleaned file
    parquet_path = config.PROCESSED_DIR / "Wednesday_clean.parquet"
    # fallback cleaned file
    csv_path = config.PROCESSED_DIR / "Wednesday_clean.csv.gz"
    # use parquet when it exists
    if parquet_path.exists():
        # read the parquet file
        return pd.read_parquet(parquet_path)
    # otherwise try the gzipped CSV
    if csv_path.exists():
        # read the gzipped CSV
        return pd.read_csv(csv_path, compression="gzip")
    # stop with a clear message when neither file exists
    raise FileNotFoundError("No cleaned Wednesday file found. Run 01_clean_data.py first.")


# fits the selector forest
def fit_forest(X, y, seed):
    """Selector forest, identical settings to script 02."""
    # random forest with the configured tree count, the given seed, all cores and balanced class weights (same settings as script 02, so methods are comparable)
    model = RandomForestClassifier(
        n_estimators=config.RANDOM_FOREST_TREES,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced",
    )
    # fit on the supplied features and labels and return the fitted model
    return model.fit(X, y)


# turns a Series of importances into a sorted table
def order_by_importance(importance):
    """Best first; ties broken by feature name so the order is reproducible."""
    # table of feature name and importance score
    frame = pd.DataFrame({"feature": importance.index, "score": importance.to_numpy()})
    # sort best first; ties broken alphabetically for reproducibility; then renumber the rows
    return frame.sort_values(["score", "feature"], ascending=[False, True]).reset_index(drop=True)


# produces both the Gini and the RFE ranking for one inner split
def rank_for_seed(X_fit, y_fit, seed, schedule):
    """Return the Gini ranking and the RFE ranking for one inner split."""
    # features still in the model; starts with all of them
    remaining = list(X_fit.columns)
    # one table per elimination round (the removed features of that round)
    groups = []          # one DataFrame per elimination round, best first inside a round
    # will hold the Gini ranking from the first fit
    gini_ranking = None

    # one round per schedule entry, plus a final round (target None) on the survivors; rounds numbered from 1
    for round_number, target in enumerate(schedule + [None], start=1):
        # refit the forest on the remaining features only
        model = fit_forest(X_fit[remaining], y_fit, seed)
        # Gini (impurity) importance of each remaining feature from this fit
        importance = pd.Series(model.feature_importances_, index=remaining)
        # features ordered best first
        ordered = order_by_importance(importance)

        # true only in the first round
        if gini_ranking is None:
            # First fit: all features, same forest as the permutation-importance selector.
            # keep a copy of the full-feature ordering as the Gini ranking
            gini_ranking = ordered.copy()
            # rank 1 = most important
            gini_ranking["rank"] = np.arange(1, len(gini_ranking) + 1)

        # last pass: no more features to remove
        if target is None:
            # Final fit on the survivors: they are ranked by importance.
            # survivors form the top of the RFE ranking; removed_in_round=0 marks them
            final = ordered.assign(removed_in_round=0)
            # leave the loop
            break

        # how many features must go to reach this round's target size
        n_remove = len(remaining) - target
        # The n_remove least important features of this fit are removed.
        # the n_remove least important features of this fit (tail of the sorted table), tagged with their round
        removed = ordered.tail(n_remove).assign(removed_in_round=round_number)
        # keep this round's removed group
        groups.append(removed)
        # names of the removed features as a set for fast lookup
        removed_names = set(removed["feature"])
        # drop them from the remaining list, keeping the original order
        remaining = [f for f in remaining if f not in removed_names]

    # Survivors first, then the last-removed group, back to the first-removed group.
    # final survivors first, then the last-removed group back to the first-removed group
    rfe_ranking = pd.concat([final] + groups[::-1], ignore_index=True)
    # assign RFE ranks 1..n in that order
    rfe_ranking["rank"] = np.arange(1, len(rfe_ranking) + 1)
    # return both rankings
    return gini_ranking, rfe_ranking


# runs the whole ranking job over the chosen seeds
def main():
    # create the command-line parser
    parser = argparse.ArgumentParser()
    # optional list of seeds to run; default is all seeds in config
    parser.add_argument("--seeds", type=int, nargs="*", default=None,
                        help="seeds to run (default: all 20 in config.SEEDS)")
    # optional smoke-test size
    parser.add_argument("--quick", type=int, default=None,
                        help="smoke test: use this many development rows; writes to outputs/rankings_quick")
    # optional override of the RFE schedule
    parser.add_argument("--schedule", type=int, nargs="*", default=None,
                        help="override the RFE schedule (feature counts after each round)")
    # read the arguments given on the command line
    args = parser.parse_args()

    # use the requested seeds, otherwise all 20 seeds from config
    seeds = args.seeds if args.seeds else config.SEEDS
    # use the requested schedule, otherwise the default
    schedule = args.schedule if args.schedule else RFE_SCHEDULE
    # quick runs write to a separate folder so real rankings are not overwritten
    out_dir = config.OUTPUT_DIR / "rankings_quick" if args.quick else config.RANKINGS_DIR
    # create the output folder if needed
    out_dir.mkdir(parents=True, exist_ok=True)

    # load the cleaned Wednesday data
    data = load_cleaned_wednesday()
    # feature columns = everything except the label
    features = [c for c in data.columns if c != "target"]
    # keep only schedule entries smaller than the feature count
    schedule = [s for s in schedule if s < len(features)]
    # check that every thesis subset size appears in the schedule
    for k in THESIS_K_VALUES:
        # a required size is missing...
        if k not in schedule:
            # ...so stop with an error message
            raise SystemExit(f"The RFE schedule must contain every thesis subset size; missing {k}.")

    # feature table
    X = data[features]
    # 0/1 attack label stored compactly
    y = data["target"].astype("int8")
    # row positions of the fixed outer development set
    development = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # restrict to the outer development rows (the outer test rows are never touched)
    X_dev, y_dev = X.iloc[development], y.iloc[development]
    # only for the smoke test
    if args.quick:
        # pick a random sample of rows (rng seed 0, without replacement), at most the number requested
        keep = np.random.default_rng(0).choice(len(X_dev), size=min(args.quick, len(X_dev)), replace=False)
        # subset the data with sorted positions so the original row order is kept
        X_dev, y_dev = X_dev.iloc[np.sort(keep)], y_dev.iloc[np.sort(keep)]

    # forest fits per seed: one per schedule entry plus the final one
    n_fits = len(schedule) + 1
    # report the setup so the run can be checked
    print(f"{len(features)} candidate features, {len(X_dev):,} development rows; "
          f"RFE schedule {[len(features)] + schedule}; {n_fits} forest fits per seed.", flush=True)

    # start time for elapsed-time messages
    start = time.time()
    # loop over seeds, counting from 1 for progress messages
    for i, seed in enumerate(seeds, start=1):
        # output file for the Gini ranking of this seed
        gini_path = out_dir / f"seed_{seed}_gini_importance.csv"
        # output file for the RFE ranking of this seed
        rfe_path = out_dir / f"seed_{seed}_rfe_random_forest.csv"
        # resume support: both files already exist
        if gini_path.exists() and rfe_path.exists():
            # report the skip
            print(f"[{i}/{len(seeds)}] seed {seed}: already done, skipped", flush=True)
            # go to the next seed
            continue

        # start time for this seed
        t0 = time.time()
        # Same inner split as script 02.
        # recreate the inner split (stratified, same test_size and seed as script 02); only the fitting part is used, the validation part is discarded
        X_fit, _, y_fit, _ = train_test_split(
            X_dev, y_dev, test_size=config.INNER_VALIDATION_SIZE, stratify=y_dev, random_state=seed)
        # compute both rankings on the inner fitting rows
        gini, rfe = rank_for_seed(X_fit, y_fit, seed, schedule)

        # add the seed as the first column of the Gini table
        gini.insert(0, "seed", seed)
        # same for the RFE table
        rfe.insert(0, "seed", seed)
        # save the Gini ranking
        gini.to_csv(gini_path, index=False)
        # save the RFE ranking
        rfe.to_csv(rfe_path, index=False)
        # progress message with timings
        print(f"[{i}/{len(seeds)}] seed {seed}: done in {time.time() - t0:.0f}s "
              f"(elapsed {(time.time() - start) / 60:.1f} min)", flush=True)

    # metadata describing how the rankings were made
    meta = {"schedule": [len(features)] + schedule, "forest_fits_per_seed": n_fits,
            "trees": config.RANDOM_FOREST_TREES, "seeds": seeds, "quick_rows": args.quick}
    # write the metadata as a JSON file
    (out_dir / "24_gini_rfe_metadata.json").write_text(json.dumps(meta, indent=2))
    # tell the user where the files went
    print("Gini and RFE rankings written to", out_dir)


# run main() only when executed as a script
if __name__ == "__main__":
    # start the job
    main()
