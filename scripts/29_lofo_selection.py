"""LOFO step 1: build the rounds and select features in each round (no test data touched).

For every round (one attack family hidden) this script
  1. builds the development rows (benign + the SEEN attack families, per-family cap) and
     the test rows, and saves the row positions (outputs/lofo/<family>/fold_indices.npz);
  2. runs INNER_SEEDS inner splits of the development rows and, on each, ranks the features
     with mutual information, permutation importance, Gini importance and RFE (Random Forest),
     with the same settings as Chapter 3 (scripts 02 and 21);
  3. computes the stability of each method and the consensus subsets (same rule as script 22).
The hidden family is never read here except to be left out.

Usage (run from the project root)
  python scripts/29_lofo_selection.py --pilot          one round, one inner split: timing and code check only
  python scripts/29_lofo_selection.py                  all rounds (can be stopped and restarted)
  python scripts/29_lofo_selection.py --folds bot      one round
  python scripts/29_lofo_selection.py --quick 20000    smoke test on a small sample (writes outputs/lofo_quick)
"""
# argparse reads the command-line options (--pilot, --folds, --quick, --data).
import argparse
# json writes the consensus subsets file.
import json
# time measures how long each inner split and the whole run take.
import time
# combinations lists all pairs of seeds for the stability comparison.
from itertools import combinations

# numpy for arrays and random draws.
import numpy as np
# pandas for the ranking tables.
import pandas as pd
# Random Forest, the model used by permutation, Gini and RFE selection.
from sklearn.ensemble import RandomForestClassifier
# Mutual information between each feature and the label.
from sklearn.feature_selection import mutual_info_classif
# Permutation importance, one of the four selection methods.
from sklearn.inspection import permutation_importance
# Used for the stratified inner split and the stratified subsamples.
from sklearn.model_selection import train_test_split

# Shared settings (sizes, number of trees, validation share).
import config
# Shared LOFO settings and helpers, imported as lc.
import lofo_common as lc


# Draws a stratified subsample (keeps the class proportions) of row positions.
def stratified_sample(n, size, y, seed):
    # If the data is not larger than the requested size, no sampling is needed.
    if n <= size:
        # Return all positions.
        return np.arange(n)
    # Stratified draw of size rows (same class proportions), seeded for reproducibility.
    idx, _ = train_test_split(np.arange(n), train_size=size, stratify=y, random_state=seed)
    # Return the chosen positions in sorted order.
    return np.sort(idx)


# Builds the Random Forest used in selection.
def forest(seed):
    # Forest with the configured number of trees, seeded, using all CPU cores, and class_weight balanced so the minority class counts fully.
    return RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=seed,
                                  n_jobs=-1, class_weight="balanced")


# Turns feature scores into a ranked table.
def ranking_frame(features, scores, **extra):
    # Table of feature, score and any extra columns (e.g. score spread).
    df = pd.DataFrame({"feature": features, "score": scores, **extra})
    # Sort by score (highest first), ties broken alphabetically by feature name so the ranking is deterministic.
    df = df.sort_values(["score", "feature"], ascending=[False, True]).reset_index(drop=True)
    # Rank 1 is the best feature.
    df["rank"] = np.arange(1, len(df) + 1)
    # Return the ranked table.
    return df


# Computes the mutual information and permutation importance rankings (and Gini scores) for one inner split.
def mi_and_pi(X_fit, y_fit, X_val, y_val, seed):
    # List of feature names.
    feats = list(X_fit.columns)
    # Stratified subsample of the fit data for mutual information (it is slow on big data).
    mi_idx = stratified_sample(len(X_fit), config.MI_SAMPLE_SIZE, y_fit.to_numpy(), seed)
    # Mutual information of each feature with the label on that subsample.
    mi = mutual_info_classif(X_fit.iloc[mi_idx], y_fit.iloc[mi_idx], random_state=seed)
    # Fit the Random Forest on the whole fit part; it serves permutation and Gini.
    model = forest(seed).fit(X_fit, y_fit)
    # Stratified subsample of the validation part for permutation importance.
    v_idx = stratified_sample(len(X_val), config.PERMUTATION_VALIDATION_SIZE, y_val.to_numpy(), seed)
    # Permutation importance on validation rows: how much balanced accuracy drops when a feature is shuffled.
    pi = permutation_importance(model, X_val.iloc[v_idx], y_val.iloc[v_idx], scoring="balanced_accuracy",
                                n_repeats=config.PERMUTATION_REPEATS, random_state=seed, n_jobs=-1)
    # Gini (impurity) importances of the fitted forest as a Series by feature name.
    gini = pd.Series(model.feature_importances_, index=feats)
    # Return the MI ranking, the permutation ranking (with score spread) and the Gini scores.
    return ranking_frame(feats, mi), ranking_frame(feats, pi.importances_mean, score_std=pi.importances_std), gini


# Sorts a Series of importances into a ranked table.
def order_by_importance(importance):
    # Table of feature names and scores.
    df = pd.DataFrame({"feature": importance.index, "score": importance.to_numpy()})
    # Sort best first, ties broken by feature name, and return it.
    return df.sort_values(["score", "feature"], ascending=[False, True]).reset_index(drop=True)


# Gini ranking and RFE ranking from repeated forest fits.
def gini_and_rfe(X_fit, y_fit, seed, schedule):
    """Same elimination procedure as script 21."""
    # Features still in the model; starts with all of them.
    remaining = list(X_fit.columns)
    # groups collects the features removed in each round; gini_ranking is filled on the first pass.
    groups, gini_ranking = [], None
    # One pass per step of the schedule plus a final pass (None); the pass number starts at 1.
    for round_number, target in enumerate(schedule + [None], start=1):
        # Refit the forest on the remaining features.
        model = forest(seed).fit(X_fit[remaining], y_fit)
        # Rank the remaining features by Gini importance.
        ordered = order_by_importance(pd.Series(model.feature_importances_, index=remaining))
        # On the first pass only (all features present)...
        if gini_ranking is None:
            # ...keep the ranking as the Gini importance ranking.
            gini_ranking = ordered.copy()
            # Give it rank numbers 1..n.
            gini_ranking["rank"] = np.arange(1, len(gini_ranking) + 1)
        # The final pass has no target size.
        if target is None:
            # Rank the last remaining features as the top group (tagged round 0).
            final = ordered.assign(removed_in_round=0)
            # Stop the loop.
            break
        # Take the least important features so that only target features remain, tagged with this round number.
        removed = ordered.tail(len(remaining) - target).assign(removed_in_round=round_number)
        # Store the removed group.
        groups.append(removed)
        # Names of the removed features.
        names = set(removed["feature"])
        # Keep only features not removed.
        remaining = [f for f in remaining if f not in names]
    # Final ranking: surviving features first, then groups removed latest to earliest, so later-removed features rank higher.
    rfe = pd.concat([final] + groups[::-1], ignore_index=True)
    # Rank numbers 1..n over that order.
    rfe["rank"] = np.arange(1, len(rfe) + 1)
    # Return the Gini ranking and the RFE ranking.
    return gini_ranking, rfe


# Jaccard overlap of two feature sets: shared features divided by all features in either.
def jaccard(a, b):
    # Size of the intersection divided by size of the union.
    return len(a & b) / len(a | b)


# Kuncheva consistency index for two subsets of size k out of p features; corrects overlap for chance.
def kuncheva(a, b, k, p):
    # (overlap times p minus k squared) divided by k times (p minus k).
    return (len(a & b) * p - k * k) / (k * (p - k))


# Computes stability and consensus subsets for one round from the saved rankings.
def stability_and_consensus(rank_dir, seeds, out_dir):
    # rows for the stability table, consensus subsets per method, and frequency tables.
    rows, consensus, freq = [], {}, []
    # Loop over the four selection methods.
    for name, key in lc.METHODS.items():
        # Load each seed's saved ranking for this method (feature and rank only).
        rankings = {s: pd.read_csv(rank_dir / f"seed_{s}_{key}.csv")[["feature", "rank"]] for s in seeds}
        # p = total number of features (counted from the first seed's ranking).
        p = rankings[seeds[0]]["feature"].nunique()
        # Space for this method's consensus subsets.
        consensus[key] = {}
        # All seeds' rankings stacked in one table with a seed column.
        allr = pd.concat([r.assign(seed=s) for s, r in rankings.items()], ignore_index=True)
        # Loop over the subset sizes k.
        for k in lc.STABILITY_K:
            # For each seed, the set of its top-k features.
            sets = {s: set(r.sort_values("rank").head(k)["feature"]) for s, r in rankings.items()}
            # All pairs of seeds to compare.
            pairs = list(combinations(seeds, 2))
            # Pairs exist only when there are at least two seeds (not in the one-seed pilot).
            if pairs:
                # Jaccard overlap for every pair of seeds.
                J = [jaccard(sets[a], sets[b]) for a, b in pairs]
                # Kuncheva index for every pair of seeds.
                K = [kuncheva(sets[a], sets[b], k, p) for a, b in pairs]
            # With a single seed there is nothing to compare.
            else:
                # Use NaN for both lists.
                J = K = [float("nan")]
            # Add one row of the stability table: means, SDs (n-1 denominator), minimum Kuncheva, and the overlap expected by chance (k squared over p).
            rows.append(dict(Method=name, k=k, Pairs=len(pairs), Features_p=p, Mean_Jaccard=np.mean(J),
                             SD_Jaccard=np.std(J, ddof=1) if len(J) > 1 else float("nan"),
                             Mean_Kuncheva=np.mean(K),
                             SD_Kuncheva=np.std(K, ddof=1) if len(K) > 1 else float("nan"),
                             Min_Kuncheva=np.min(K), Chance_overlap=k * k / p))
            # For each feature, count the seeds where it ranked within the top k and its mean rank.
            summ = (allr.groupby("feature").agg(selection_count=("rank", lambda v, k=k: int((v <= k).sum())),
                                                average_rank=("rank", "mean")).reset_index())
            # Order by times selected (most first), then lower average rank, then name.
            summ = summ.sort_values(["selection_count", "average_rank", "feature"],
                                    ascending=[False, True, True]).reset_index(drop=True)
            # Consensus subset: the top k features from this ordering, stored under method and k.
            consensus[key][str(k)] = summ.head(k)["feature"].tolist()
            # Keep this table with the method and k for the frequency file.
            freq.append(summ.head(k).assign(method=name, k=k))
    # Save the stability table.
    pd.DataFrame(rows).to_csv(out_dir / "stability_by_k.csv", index=False)
    # Save how often each feature was selected.
    pd.concat(freq, ignore_index=True).to_csv(out_dir / "selection_frequency_by_k.csv", index=False)
    # Save the consensus subsets as JSON.
    (out_dir / "consensus_subsets.json").write_text(json.dumps(consensus, indent=1))


# Main entry point for step 1 of LOFO.
def main():
    # Command-line parser.
    ap = argparse.ArgumentParser()
    # Option: which hidden families to run (default all eligible).
    ap.add_argument("--folds", nargs="*", default=None, help="hidden families to run (default: all eligible)")
    # Option: pilot run (first round, one inner split) to check timing.
    ap.add_argument("--pilot", action="store_true", help="first round only, one inner split; writes outputs/lofo_pilot")
    # Option: smoke test with this many development rows.
    ap.add_argument("--quick", type=int, default=None, help="smoke test: this many development rows per round")
    # Option: alternative data file for smoke tests.
    ap.add_argument("--data", default=None, help="alternative data file (smoke tests)")
    # Read the options.
    args = ap.parse_args()

    # Output folder: lofo_pilot for a pilot, lofo_quick for a quick test, otherwise lofo.
    base = config.OUTPUT_DIR / ("lofo_pilot" if args.pilot else "lofo_quick" if args.quick else "lofo")
    # Pilot uses one inner seed; otherwise all 20.
    seeds = lc.INNER_SEEDS[:1] if args.pilot else lc.INNER_SEEDS
    # Path is only needed for the optional --data option.
    from pathlib import Path
    # Load the cleaned data (the alternative file if given).
    data = lc.load_data(Path(args.data) if args.data else None)
    # Names of the model features.
    features = lc.feature_columns(data)
    # Flag which flows lie in test blocks (same for every round).
    is_test = lc.assign_test_blocks(data)
    # Rounds to run: those requested, or all families with enough flows.
    hidden_list = args.folds or lc.eligible_hidden_families(data)
    # In pilot mode...
    if args.pilot:
        # ...run only the first round.
        hidden_list = hidden_list[:1]
    # Print the dataset size, number of features, rounds and number of inner splits.
    print(f"{len(data):,} flows, {len(features)} features; rounds: {hidden_list}; inner splits: {len(seeds)}", flush=True)
    # RFE schedule limited to sizes below the number of available features.
    schedule = [s for s in lc.RFE_SCHEDULE if s < len(features)]
    # Check every stability k...
    for k in lc.STABILITY_K:
        # ...is a step of the RFE schedule, so RFE can give a subset of exactly that size.
        assert k in schedule, f"RFE schedule must contain k={k}"

    # Start time of the whole run, for progress messages.
    t_all = time.time()
    # One round per hidden family.
    for hidden in hidden_list:
        # Folder for this round's outputs.
        out_dir = base / hidden
        # Folder for this round's per-seed rankings.
        rank_dir = out_dir / "rankings"
        # Create the folder if missing.
        rank_dir.mkdir(parents=True, exist_ok=True)
        # Build the row sets for this round; the hidden family is only left out.
        fold = lc.build_fold(data, hidden, is_test)
        # In quick mode...
        if args.quick:
            # ...pick a random sample of development rows (fixed seed 0).
            keep = np.sort(np.random.default_rng(0).choice(len(fold["dev"]), size=min(args.quick, len(fold["dev"])), replace=False))
            # ...and shrink the development set to it.
            fold["dev"] = fold["dev"][keep]
        # Save the fold and get its summary.
        meta = lc.save_fold(hidden, fold, out_dir)
        # Print the round's row counts.
        print(f"\n=== hidden family: {hidden} | development rows {meta['dev_rows']:,} {meta['dev_counts']} | "
              f"benign test {meta['benign_test_rows']:,} | hidden {meta['hidden_rows']:,}", flush=True)
        # Development rows (benign plus seen attack families) only; test rows are not touched.
        dev = data.iloc[fold["dev"]]
        # Features X and binary label y, with a fresh 0..n index.
        X, y = dev[features].reset_index(drop=True), dev["target"].astype("int8").reset_index(drop=True)
        # Loop over the inner splits (one seed each).
        for i, seed in enumerate(seeds, start=1):
            # Expected ranking files for this seed, one per method.
            paths = [rank_dir / f"seed_{seed}_{key}.csv" for key in lc.METHODS.values()]
            # If all four files already exist...
            if all(p.exists() for p in paths):
                # ...report that this seed was done earlier...
                print(f"  [{i}/{len(seeds)}] seed {seed}: done earlier, skipped", flush=True)
                # ...and skip it, so a stopped run can be restarted.
                continue
            # Start time for this inner split.
            t0 = time.time()
            # Stratified inner split: the fit part and a validation part (config share), seeded.
            X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=config.INNER_VALIDATION_SIZE,
                                                          stratify=y, random_state=seed)
            # Mutual information and permutation rankings (Gini output unused here).
            mi, pi, _ = mi_and_pi(X_fit, y_fit, X_val, y_val, seed)
            # Gini and RFE rankings.
            gini, rfe = gini_and_rfe(X_fit, y_fit, seed, schedule)
            # Loop over the four ranking tables with their method keys.
            for df, key in zip([mi, pi, gini, rfe], lc.METHODS.values()):
                # Add the seed as the first column.
                df.insert(0, "seed", seed)
                # Save the ranking for this seed and method.
                df.to_csv(rank_dir / f"seed_{seed}_{key}.csv", index=False)
            # Print the time taken for this inner split and the total so far.
            print(f"  [{i}/{len(seeds)}] seed {seed}: {time.time() - t0:.0f}s "
                  f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)
        # Compute stability and consensus subsets from the saved rankings.
        stability_and_consensus(rank_dir, seeds, out_dir)
        # Read back the stability table.
        st = pd.read_csv(out_dir / "stability_by_k.csv")
        # Only print it when there are several seeds.
        if len(seeds) > 1:
            # Print stability results for the evaluation k values, rounded.
            print(st[st.k.isin(lc.K_EVAL)][["Method", "k", "Mean_Jaccard", "Mean_Kuncheva", "Min_Kuncheva"]]
                  .round(3).to_string(index=False), flush=True)
    # Print total run time and output folder.
    print(f"\nFinished in {(time.time() - t_all) / 60:.1f} min. Output: {base}")


# Run main() only when the file is executed directly.
if __name__ == "__main__":
    # Start the run.
    main()
