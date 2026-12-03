"""Why is permutation-importance (PI) selection unstable? Three diagnostics.

 1. Resolution: how large are PI scores of ranks 3-20 compared with one row
    of the 20,000-row PI validation sample?
 2. Redundancy: how many features have a partner with |Spearman| > 0.9?
 3. Cluster-level stability: group features with |Spearman| >= 0.90 and
    recompute Jaccard on clusters instead of single features.
Reads saved rankings and the cleaned Wednesday development rows only.
Run from scripts folder:  %run "../scripts/09_pi_instability_diagnostics.py"
"""
# itertools.combinations makes every pair of seeds.
import itertools
# JSON is used to save the diagnostic summary.
import json

# NumPy handles the correlation matrix and means.
import numpy as np
# pandas reads the rankings and data.
import pandas as pd
# SciPy hierarchical clustering functions: linkage builds the tree, fcluster cuts it into clusters.
from scipy.cluster.hierarchy import fcluster, linkage
# squareform converts a full distance matrix to the condensed form linkage needs.
from scipy.spatial.distance import squareform

# Shared paths and settings come from config.py.
import config

# Load the cleaned Wednesday data.
W = pd.read_parquet(config.PROCESSED_DIR / "Wednesday_clean.parquet")
# Load the saved row positions of the development set (outer test rows are not used).
dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
# Development-set features only, with the target column removed.
Xd = W.drop(columns="target").iloc[dev]


# Return each seed's top-k set for a method; if mapper is given, features are replaced by their cluster number first.
def top_sets(method, mapper=None):
    # Dictionary seed -> set of selected features (or clusters).
    out = {}
    # Loop over the 20 seeds.
    for s in config.SEEDS:
        # Read this seed's ranking for the method, ordered by rank.
        d = pd.read_csv(config.RANKINGS_DIR / f"seed_{s}_{method}.csv").sort_values("rank")
        # Take the names of the top-k features.
        feats = d.head(config.TOP_K).feature
        # Store them as a set of features, or as a set of cluster labels if a mapper was given.
        out[s] = set(feats) if mapper is None else {mapper[f] for f in feats}
    # Return the dictionary of sets.
    return out


# Average Jaccard similarity over all pairs of the sets.
def mean_jaccard(sets):
    # Jaccard for each pair (shared divided by combined size), then the mean.
    return float(np.mean([len(sets[a] & sets[b]) / len(sets[a] | sets[b])
                          for a, b in itertools.combinations(sets, 2)]))


# 1. Resolution ---------------------------------------------------------
# Start the list that collects one row of numbers per seed.
rows = []
# Loop over the 20 seeds.
for s in config.SEEDS:
    # Read this seed's permutation-importance ranking, ordered by rank.
    d = pd.read_csv(config.RANKINGS_DIR / f"seed_{s}_permutation_importance.csv").sort_values("rank")
    # Keep the top-k rows.
    top = d.head(config.TOP_K)
    # Record the seed, how many top-20 features scored above 0.001, and the scores at rank 3 and rank 20.
    rows.append({"seed": s, "features_above_0.001": int((top.score > 1e-3).sum()),
                 "score_rank3": top.score.iloc[2], "score_rank20": top.score.iloc[19]})
# Convert the rows to a table.
res = pd.DataFrame(rows)
# The accuracy change caused by one validation row out of the 20,000-row permutation validation sample.
one_row = 1.0 / config.PERMUTATION_VALIDATION_SIZE
# Print the section heading.
print("1. PI resolution")
# Print how many top-20 features have a score above 0.001, averaged over seeds.
print(f"   features with PI > 0.001 in the top-20 (mean over seeds): {res['features_above_0.001'].mean():.1f}")
# Print the average score at rank 20.
print(f"   mean PI score at rank 20: {res.score_rank20.mean():.6f}")
# Print what one validation row is worth in accuracy and how many rows the rank-20 score equals.
print(f"   one validation row = {one_row:.6f} of accuracy (rank-20 score = {res.score_rank20.mean()/one_row:.1f} rows)")

# 2. Redundancy -----------------------------------------------------------
# Absolute Spearman correlation between all pairs of development-set features, with undefined values set to 0.
corr = Xd.corr(method="spearman").abs().fillna(0).to_numpy().copy()
# Set each feature's correlation with itself to 0 so it is not counted as its own partner.
np.fill_diagonal(corr, 0)
# List of feature names in the same order as the correlation matrix.
names = list(Xd.columns)
# Print how many features have at least one partner with correlation above 0.9.
print(f"2. Features with a partner |rho| > 0.9: {(corr.max(axis=1) > 0.9).sum()} of {len(names)}")

# 3. Cluster-level stability ----------------------------------------------
# Convert correlation to distance: highly correlated features are close.
dist = 1 - corr
# Set the diagonal distance to 0.
np.fill_diagonal(dist, 0)
# Make the matrix exactly symmetric by averaging with its transpose.
dist = (dist + dist.T) / 2
# Cluster with average linkage and cut the tree at distance 0.10 (correlation about 0.90) to get a cluster number for every feature.
labels = fcluster(linkage(squareform(dist, checks=False), "average"), t=0.10, criterion="distance")
# Map each feature name to its cluster number.
mapper = dict(zip(names, labels))
# Print how many clusters were formed.
print(f"3. Clusters at |rho| >= 0.90: {len(set(labels))} from {len(names)} features")
# Dictionary to hold the stability results.
summary = {}
# Loop over both selection methods.
for method in ["mutual_information", "permutation_importance"]:
    # Mean pairwise Jaccard using single features.
    j = mean_jaccard(top_sets(method))
    # Mean pairwise Jaccard when features are replaced by their clusters.
    jc = mean_jaccard(top_sets(method, mapper))
    # Store both values for this method.
    summary[method] = {"feature_jaccard": j, "cluster_jaccard": jc}
    # Print the feature-level and cluster-level values.
    print(f"   {method}: feature-level Jaccard {j:.3f} -> cluster-level {jc:.3f}")
# Save the summary as JSON.
(config.STABILITY_DIR / "pi_instability_diagnostics.json").write_text(json.dumps(summary, indent=2))
# Save the per-seed resolution table as CSV.
res.to_csv(config.STABILITY_DIR / "pi_resolution_by_seed.csv", index=False)
