"""Why is permutation-importance (PI) selection unstable? Four controlled tests.

Question: is the instability of the PI top-k subsets caused by (a) noise in the permutation step itself,
(b) a validation sample that is too small, (c) randomness of the fitted Random Forest, or (d) redundant
(highly correlated) features that share importance?

Everything uses Wednesday DEVELOPMENT rows only (the outer test rows and all Friday data are never touched).
For each of N_SEEDS inner splits (same split recipe as script 02) the script computes PI rankings under
different conditions and then measures how similar the top-k subsets are across seeds (mean pairwise
Kuncheva index) and between replicates of the same seed:

  A  baseline      : RF seed = split seed, 20,000-row validation sample, 5 repeats (as in script 02)
  B  perm. noise   : same fitted model and same validation sample as A, different permutation random state
  C  model noise   : refit the RF with a different random_state on the same fitting data, same validation sample
  D  larger sample : same model as A, validation sample of D_ROWS rows (default: whole inner validation set), 3 repeats
  E  de-correlated : same model/sample as A, but only one representative feature per correlation cluster
                     (|Spearman| >= 0.90, clusters from development rows) is permuted and ranked

Reading the result (descriptive, not proof of cause):
  * B or C low  -> the ranking is unstable even when the data are identical: noise, not the data, drives it.
  * D higher than A -> the 20,000-row validation sample was too small.
  * E higher than A (same k, comparable chance level) -> redundancy contributes to the instability.
Outputs: outputs/stability/pi_instability_causes.csv (+ .json summary), resumable per seed in
outputs/stability/pi_causes_tmp/.   Run:  %run "../scripts/18_pi_instability_causes.py"
"""
# itertools makes seed pairs, json saves results, os reads environment settings, time measures run time
import itertools, json, os, time
# numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# Hierarchical clustering tools (linkage builds the tree, fcluster cuts it into clusters)
from scipy.cluster.hierarchy import fcluster, linkage
# squareform converts a full distance matrix to the condensed form linkage needs
from scipy.spatial.distance import squareform
# Random Forest is the model whose permutation importance is ranked
from sklearn.ensemble import RandomForestClassifier
# permutation_importance measures the drop in score when a feature's values are shuffled
from sklearn.inspection import permutation_importance
# train_test_split reproduces the inner split of script 02
from sklearn.model_selection import train_test_split
# Project config
import config

# Number of inner-split seeds to use; taken from environment variable PI_CAUSES_SEEDS, default 10
N_SEEDS = int(os.environ.get("PI_CAUSES_SEEDS", 10))          # first N of config.SEEDS (42..)
# Cap on validation rows for condition D; from environment variable PI_CAUSES_D_ROWS, default 10**9 (i.e. the whole validation set)
D_ROWS = int(os.environ.get("PI_CAUSES_D_ROWS", 10**9))       # cap for condition D (default: whole validation set)
# Subset sizes k at which stability is measured
KS = [10, 20]
# The first N_SEEDS seeds from the config (42, 43, ...)
SEEDS = config.SEEDS[:N_SEEDS]
# Folder for per-seed temporary results (allows resuming) and its creation (two statements on one line)
TMP = config.STABILITY_DIR / "pi_causes_tmp"; TMP.mkdir(parents=True, exist_ok=True)


# Load the cleaned Wednesday data
def load():
    # Path to the cleaned parquet file
    p = config.PROCESSED_DIR / "Wednesday_clean.parquet"
    # Read parquet if it exists, otherwise the gzip CSV copy
    return pd.read_parquet(p) if p.exists() else pd.read_csv(p.with_suffix(".csv.gz"), compression="gzip")


# Kuncheva stability index of two subsets of size k out of n features
def kuncheva(a, b, k, n):
    # Number of shared features
    r = len(a & b)
    # Kuncheva formula; 1 = identical subsets, about 0 = chance-level overlap
    return (r * n - k * k) / (k * (n - k))


# Mean pairwise Kuncheva index over a list of subsets
def pair_mean(sets, k, n):
    # All unordered pairs of subsets
    pairs = list(itertools.combinations(sets, 2))
    # Average the Kuncheva values over all pairs
    return float(np.mean([kuncheva(a, b, k, n) for a, b in pairs]))


# Permutation-importance ranking of features for a fitted model
def rank(model, Xv, yv, repeats, rs, cols=None):
    # Default to ranking all columns; otherwise only the given columns
    cols = list(Xv.columns) if cols is None else cols
    # Shuffle each feature rs-seeded `repeats` times and measure drop in balanced accuracy on the validation data (all cores)
    pi = permutation_importance(model, Xv, yv, scoring="balanced_accuracy", n_repeats=repeats, random_state=rs, n_jobs=-1)
    # Average importance per feature, restricted to cols, sorted largest first; mergesort is stable so ties keep a fixed order
    return pd.Series(pi.importances_mean, index=Xv.columns).loc[cols].sort_values(ascending=False, kind="mergesort")


# Turns a PI score Series into an ordered list of feature names with a deterministic tie-break
def ranking_ok(s):  # deterministic tie-breaking by name
    # Sort by score descending then by feature name ascending (deterministic tie-breaking) and return the names as a list
    return s.reset_index().sort_values([0, "index"], ascending=[False, True])["index"].tolist()


# Main routine
def main():
    # Start time for the total run time
    t0 = time.time()
    # Load Wednesday data and list its feature names (two statements on one line)
    W = load(); feats = [c for c in W.columns if c != "target"]
    # Feature table and integer labels
    X, y = W[feats], W["target"].astype("int8")
    # Row positions of the Wednesday development set (outer test and Friday never used)
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # Development features and labels
    Xd, yd = X.iloc[dev], y.iloc[dev]

    # clusters once, from development rows only (not per seed); representative = best mean MI over the 20 saved MI rankings
    # Sample up to 100,000 development rows for the correlation calculation, fixed random state 0
    samp = Xd.sample(n=min(100_000, len(Xd)), random_state=0)
    # Absolute Spearman correlation matrix (missing values set to 0, writable copy), then zero its diagonal (two statements on one line)
    corr = samp.corr(method="spearman").abs().fillna(0).to_numpy().copy(); np.fill_diagonal(corr, 0)
    # Convert to distance 1 - |rho|, zero the diagonal and make it exactly symmetric (three statements on one line)
    dist = 1 - corr; np.fill_diagonal(dist, 0); dist = (dist + dist.T) / 2
    # Average-linkage clustering cut at distance 0.10, i.e. features with |rho| >= 0.90 join the same cluster
    labels = fcluster(linkage(squareform(dist, checks=False), "average"), t=0.10, criterion="distance")
    # Mean MI score of every feature over the saved MI rankings of all seeds
    mi = pd.concat([pd.read_csv(config.RANKINGS_DIR / f"seed_{s}_mutual_information.csv").set_index("feature").score for s in config.SEEDS], axis=1).mean(axis=1)
    # For each cluster keep the feature with the highest mean MI as its representative
    reps = [mi[[f for f, l in zip(feats, labels) if l == c]].idxmax() for c in sorted(set(labels))]
    # Report how many clusters (representatives) were found
    print(f"{len(feats)} features -> {len(reps)} correlation clusters (|rho| >= 0.90); representatives kept for condition E")

    # Loop over the inner-split seeds
    for seed in SEEDS:
        # Path of this seed's temporary result file
        out = TMP / f"seed_{seed}.json"
        # If this seed was already computed in an earlier run
        if out.exists():
            # Report and skip it (resume support) (print and continue on one line)
            print(f"seed {seed}: done (resumable)"); continue
        # Start time for this seed
        ts = time.time()
        # Inner split of development rows: fitting part and validation part, stratified by label, with validation size from the config and this seed
        Xf, Xv, yf, yv = train_test_split(Xd, yd, test_size=config.INNER_VALIDATION_SIZE, stratify=yd, random_state=seed)
        # Function that fits a Random Forest on the fitting part with a given random_state
        rf = lambda rs: RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=rs, n_jobs=-1, class_weight="balanced").fit(Xf, yf)
        # Condition A model: forest seed = split seed
        m_a = rf(seed)
        # Index of a validation sample of up to 20,000 rows drawn with this seed
        vi = Xv.sample(n=min(config.PERMUTATION_VALIDATION_SIZE, len(Xv)), random_state=seed).index
        # Validation features and labels for that sample
        Xa, ya = Xv.loc[vi], yv.loc[vi]
        # Condition A: baseline ranking with the configured number of permutation repeats
        res = {"A": rank(m_a, Xa, ya, config.PERMUTATION_REPEATS, seed)}
        # Condition B: same model and sample, different permutation random state (seed + 1000)
        res["B"] = rank(m_a, Xa, ya, config.PERMUTATION_REPEATS, seed + 1000)
        # Condition C: refit the forest with a different seed (seed + 5000), same validation sample and permutation seed
        res["C"] = rank(rf(seed + 5000), Xa, ya, config.PERMUTATION_REPEATS, seed)
        # Index of the larger validation sample for D (up to D_ROWS rows)
        vd = Xv.sample(n=min(D_ROWS, len(Xv)), random_state=seed).index
        # Condition D: same model, larger validation sample, 3 repeats
        res["D"] = rank(m_a, Xv.loc[vd], yv.loc[vd], 3, seed)
        # Condition E: same model and sample as A, but only the cluster representatives are permuted and ranked
        res["E"] = rank(m_a, Xa, ya, config.PERMUTATION_REPEATS, seed, cols=reps)
        # Convert each ranking to an ordered feature list
        save = {k: ranking_ok(v) for k, v in res.items()}
        # Also save baseline importance scores (rounded) to describe the score structure
        save["A_scores"] = res["A"].round(6).to_dict()
        # Save this seed's results to JSON and print timing (two statements on one line)
        out.write_text(json.dumps(save)); print(f"seed {seed} done in {time.time()-ts:.0f}s")

    # Reload all seeds' saved results
    R = {s: json.loads((TMP / f"seed_{s}.json").read_text()) for s in SEEDS}
    # Number of all features and number of cluster representatives (two statements)
    n_all, n_rep = len(feats), len(reps)
    # Will collect result rows for the output table
    rows = []
    # Loop over subset sizes
    for k in KS:
        # Between-seed conditions A, D and E: label and size of feature pool
        for cond, label, n in [("A", "A baseline (20k validation rows)", n_all), ("D", "D larger validation sample", n_all), ("E", "E one feature per correlation cluster", n_rep)]:
            # Skip if k is not smaller than the pool size (if and continue on one line)
            if k >= n: continue
            # Top-k subset from each seed
            sets = [set(R[s][cond][:k]) for s in SEEDS]
            # Add the mean pairwise Kuncheva between seeds for this condition
            rows.append({"k": k, "condition": label, "between_seeds_kuncheva": pair_mean(sets, k, n), "n_features_in_pool": n})
        # Within-seed conditions B and C
        for cond, label in [("B", "B same model, new permutation draws"), ("C", "C refit RF, same data")]:
            # Kuncheva between the top-k of baseline A and the top-k of B or C for the same seed
            vals = [kuncheva(set(R[s]["A"][:k]), set(R[s][cond][:k]), k, n_all) for s in SEEDS]
            # Add the mean of these values as the result row
            rows.append({"k": k, "condition": label + " (vs A, same seed)", "between_seeds_kuncheva": float(np.mean(vals)), "n_features_in_pool": n_all})
    # Result table
    df = pd.DataFrame(rows)
    # PI score structure of baseline
    # Matrix of baseline PI scores per seed, each sorted largest first (rank 1 first)
    sc = pd.DataFrame([pd.Series(R[s]["A_scores"]).sort_values(ascending=False).values for s in SEEDS])
    # Summary dictionary: number of seeds and clusters
    summ = {"n_seeds": len(SEEDS), "n_clusters": n_rep,
            # Mean PI score at ranks 1, 5, 10 and 20 (columns 0, 4, 9, 19)
            "mean_PI_rank1": float(sc.iloc[:, 0].mean()), "mean_PI_rank5": float(sc.iloc[:, 4].mean()), "mean_PI_rank10": float(sc.iloc[:, 9].mean()), "mean_PI_rank20": float(sc.iloc[:, 19].mean()),
            # Mean number of features per seed with PI score above 0.001
            "mean_n_features_PI_above_0.001": float((sc > 1e-3).sum(axis=1).mean())}
    # Save the result table
    df.to_csv(config.STABILITY_DIR / "pi_instability_causes.csv", index=False)
    # Save the summary as JSON
    (config.STABILITY_DIR / "pi_instability_causes.json").write_text(json.dumps(summ, indent=2))
    # Print explanatory heading
    print("\nMean Kuncheva index of the PI top-k subsets (1 = identical, 0 = chance level)")
    # Print the table rounded to 3 decimals
    print(df.round(3).to_string(index=False))
    # Print the PI score summary
    print("\nPI score structure (baseline):", json.dumps(summ, indent=1))
    # Print the total run time
    print(f"\nTotal time {time.time()-t0:.0f}s")


# Run only when executed directly
if __name__ == "__main__":
    # Start the analysis
    main()
