"""LOFO exploratory check (appendix): do the random subsets that detect web_attack contain Fwd IAT Min?

Decided after the ablation of script 32 and labelled exploratory.  It trains no model.  It rebuilds the
random feature subsets of the web_attack round with the same formula as script 30, marks which of them
contain Fwd IAT Min, and splits the SAVED hidden-family recalls of script 30 by that mark.

Usage (project root):  python scripts/37_random_subsets_fwd_iat_min.py
Output: outputs/lofo/analysis/web_attack_random_subsets_fwd_iat_min.csv (one row per random subset)
        and web_attack_random_subsets_fwd_iat_min_summary.csv (mean, minimum, maximum and count by group)
"""
# json reads the cleaning log that holds the 66 feature names in their original order.
import json

# numpy draws the random subsets exactly as script 30 does.
import numpy as np
# pandas reads the saved results and writes the tables.
import pandas as pd

# Shared paths from config.py.
import config
# Shared LOFO settings (family order, random seed base) from lofo_common.py.
import lofo_common as lc

# The hidden family examined in this check.
HIDDEN = "web_attack"
# The feature whose presence is tested.
FEATURE = "Fwd IAT Min"


# Draws a random subset in the same way as random_subset() in script 30 (same seed formula, same sorting).
def random_subset(features, hidden, k, draw):
    # Generator seeded from the base, the family's position, k and the draw number.
    rng = np.random.default_rng(lc.RANDOM_SEED_BASE + 1000 * lc.FAMILIES.index(hidden) + 10 * k + draw)
    # Choose k features without repeats and return them sorted.
    return sorted(rng.choice(features, size=k, replace=False).tolist())


# Runs the check.
def main():
    # The 66 feature names in the order used by the main run, read from the cleaning log of experiment 2.
    features = json.loads((config.AUDIT_DIR / "lofo_cleaning_log.json").read_text(encoding="utf-8"))["features"]
    # Stop if the list does not have the expected length.
    assert len(features) == 66, "unexpected number of features"
    # Stop if the feature of interest is not in the list.
    assert FEATURE in features, "feature not found"
    # All saved results of experiment 2.
    runs = pd.read_csv(lc.LOFO_DIR / "lofo_evaluation_runs.csv")
    # Keep the hidden-family test set of the web_attack round and the random subsets only.
    runs = runs[(runs.eval_set == "hidden") & (runs.hidden_family == HIDDEN) & (runs.method == "Random subset")]
    # Mean hidden recall (in percent) over the five model seeds, for each classifier, subset size and draw.
    recall = runs.groupby(["k", "draw", "classifier"]).recall.mean().mul(100).unstack("classifier")
    # Mark each (k, draw) subset by whether it contains the feature.
    recall["has_feature"] = [FEATURE in random_subset(features, HIDDEN, int(k), int(d)) for k, d in recall.index]
    # Turn the index into columns for saving.
    table = recall.reset_index()
    # Save one row per random subset.
    table.to_csv(lc.LOFO_DIR / "analysis" / "web_attack_random_subsets_fwd_iat_min.csv", index=False)
    # Summarise by group and classifier: mean, minimum, maximum and number of subsets.
    summary = (table.melt(id_vars=["k", "draw", "has_feature"], value_vars=["Random Forest", "XGBoost"],
                          var_name="classifier", value_name="recall")
               .groupby(["classifier", "has_feature"]).recall.agg(["mean", "min", "max", "count"]).round(1).reset_index())
    # Save the summary.
    summary.to_csv(lc.LOFO_DIR / "analysis" / "web_attack_random_subsets_fwd_iat_min_summary.csv", index=False)
    # Print the summary for the notebook.
    print(summary.to_string(index=False))


# Run main() when the script is started directly.
if __name__ == "__main__":
    main()
