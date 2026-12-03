"""Calculate feature-selection stability and consensus subsets.

This script reads the complete rankings produced by 02_run_20_seeds.py.
It calculates selection frequencies, pairwise Jaccard similarity, Kuncheva's
index, and frequency-based consensus subsets for both methods.
"""

# JSON is used to read run metadata and save the stability summary.
import json
# combinations generates every unique pair of seeds for the pairwise stability scores.
from itertools import combinations

# NumPy provides mean, standard deviation, min and max.
import numpy as np
# pandas reads the ranking CSVs and builds the summary tables.
import pandas as pd

# Shared paths and settings (TOP_K, SEEDS) come from config.py.
import config


# Read each seed's ranking file for one method and keep its top-k features as a set.
def load_top_k_sets(method_name):
    """Load the top-k feature set for every completed seed."""

    # Dictionary mapping seed -> set of its top-k feature names.
    top_sets = {}

    # Loop over the 20 seeds in config.SEEDS.
    for seed in config.SEEDS:
        # Build the path of this seed's ranking file for this method.
        ranking_path = (
            config.RANKINGS_DIR
            / f"seed_{seed}_{method_name}.csv"
        )

        # Check the ranking file exists.
        if not ranking_path.exists():
            # Stop with a message pointing to the script that creates the rankings.
            raise FileNotFoundError(
                f"Missing ranking file: {ranking_path}. "
                "Run 02_run_20_seeds.py first."
            )

        # Read this seed's full ranking table.
        ranking = pd.read_csv(ranking_path)
        # Store this seed's selected features as a set (order does not matter for overlap measures).
        top_sets[seed] = set(
            ranking.sort_values("rank")
            .head(config.TOP_K)["feature"]
            .tolist()
        )

    # Return the dictionary of top-k sets, one per seed.
    return top_sets


# Compute Jaccard and Kuncheva stability over all pairs of seeds; feature_count is the size of the candidate pool.
def calculate_pairwise_metrics(top_sets, feature_count):
    """Calculate pairwise Jaccard and Kuncheva values."""

    # List that collects the Jaccard value of every seed pair.
    jaccard_values = []
    # List that collects the Kuncheva value of every seed pair.
    kuncheva_values = []

    # Compare every unique pair of seed-specific top-k selections.
    # Loop over every unique pair of seeds (190 pairs for 20 seeds).
    for first_seed, second_seed in combinations(sorted(top_sets), 2):
        # Top-k set of the first seed in the pair.
        first_set = top_sets[first_seed]
        # Top-k set of the second seed in the pair.
        second_set = top_sets[second_seed]
        # Number of features both seeds selected.
        intersection_size = len(first_set.intersection(second_set))
        # Number of distinct features selected by either seed.
        union_size = len(first_set.union(second_set))

        # Jaccard measures overlap relative to the union of the two sets.
        # Jaccard = shared features divided by all distinct features (1 = identical sets, 0 = nothing in common).
        jaccard_values.append(intersection_size / union_size)

        # Kuncheva adjusts the overlap for the expected random overlap.
        # k is the subset size (config.TOP_K, 20).
        k = config.TOP_K
        # Overlap expected by pure chance when two random size-k subsets are drawn from the candidate pool.
        expected_overlap = (k * k) / feature_count
        # Largest possible overlap above chance, used to scale Kuncheva's index.
        denominator = k - expected_overlap
        # Kuncheva index: (observed overlap minus chance overlap) divided by (k minus chance overlap); 1 = identical, about 0 = chance level.
        kuncheva_values.append(
            (intersection_size - expected_overlap) / denominator
        )

    # Return summary statistics (sample standard deviation, ddof=1) of the pairwise values.
    return {
        "pair_count": len(jaccard_values),
        "jaccard_mean": float(np.mean(jaccard_values)),
        "jaccard_std": float(np.std(jaccard_values, ddof=1)),
        "jaccard_min": float(np.min(jaccard_values)),
        "jaccard_max": float(np.max(jaccard_values)),
        "kuncheva_mean": float(np.mean(kuncheva_values)),
        "kuncheva_std": float(np.std(kuncheva_values, ddof=1)),
        "kuncheva_min": float(np.min(kuncheva_values)),
        "kuncheva_max": float(np.max(kuncheva_values)),
    }


# Count how many seeds selected each feature.
def create_frequency_table(top_sets):
    """Create a table showing how often every feature was selected."""

    # Dictionary: feature -> number of seeds that selected it.
    frequency = {}
    # Loop over each seed's selected set.
    for selected_features in top_sets.values():
        # Loop over each feature in that set.
        for feature in selected_features:
            # Add one to this feature's count, starting from 0 the first time it is seen.
            frequency[feature] = frequency.get(feature, 0) + 1

    # Turn the counts into a table with count and fraction of seeds (selection_frequency).
    table = pd.DataFrame(
        [
            {
                "feature": feature,
                "selection_count": count,
                "selection_frequency": count / len(top_sets),
            }
            for feature, count in frequency.items()
        ]
    )
    # Return the table sorted by most-selected first, ties by feature name, with a clean index.
    return table.sort_values(
        ["selection_count", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)


# Summarise selection count and average rank of every feature across all seeds (uses full rankings, so never-selected features are included).
def create_rank_summary(method_name):
    """Summarise selection frequency and average rank across all seeds."""

    # List that collects each seed's feature/rank table.
    rows = []
    # Loop over the 20 seeds.
    for seed in config.SEEDS:
        # Build this seed's ranking file path.
        ranking_path = (
            config.RANKINGS_DIR / f"seed_{seed}_{method_name}.csv"
        )
        # Read the full ranking.
        ranking = pd.read_csv(ranking_path)
        # Keep only feature and rank columns and tag them with the seed.
        rows.append(ranking[["feature", "rank"]].assign(seed=seed))

    # Stack all 20 seed tables into one long table.
    all_rankings = pd.concat(rows, ignore_index=True)
    # Group by feature to compute count of seeds with rank <= TOP_K and the mean rank.
    summary = (
        all_rankings.groupby("feature")
        .agg(
            selection_count=("rank", lambda values: int((values <= config.TOP_K).sum())),
            average_rank=("rank", "mean"),
        )
        .reset_index()
    )
    # Convert the selection count into a fraction of the seeds.
    summary["selection_frequency"] = (
        summary["selection_count"] / len(config.SEEDS)
    )
    # Return the summary sorted by selection count (high first), then average rank (low first), then name; this order breaks ties for the consensus subsets.
    return summary.sort_values(
        ["selection_count", "average_rank", "feature"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


# Compute stability for both methods and save consensus feature lists.
def main():
    """Load rankings, calculate stability, and save consensus results."""

    # Read both methods' top-20 selections across all 20 seeds.
    # Top-k set per seed for Mutual Information.
    mi_sets = load_top_k_sets("mutual_information")
    # Top-k set per seed for permutation importance.
    permutation_sets = load_top_k_sets("permutation_importance")

    # The fixed candidate-pool size is needed for Kuncheva's index.
    # Location of the metadata saved by 02_run_20_seeds.py.
    metadata_path = config.RANKINGS_DIR / "20_seed_experiment_metadata.json"
    # Read that metadata back from JSON.
    metadata = json.loads(metadata_path.read_text())
    # Number of candidate features, needed for Kuncheva's chance correction.
    feature_count = int(metadata["feature_count"])

    # Create frequency tables for both feature-selection methods.
    # Rank summaries include every candidate feature and provide the
    # tie-breaking information needed to build exactly TOP_K consensus sets.
    # Rank summary (selection count and average rank) for Mutual Information.
    mi_frequency = create_rank_summary("mutual_information")
    # Rank summary for permutation importance.
    permutation_frequency = create_rank_summary("permutation_importance")

    # Add features that were never selected so the table covers all features.
    # Set that will hold every feature name seen in the rankings.
    all_features = set()
    # Loop over the seed-42 ranking files of both methods.
    for ranking_path in config.RANKINGS_DIR.glob("seed_42_*.csv"):
        # Read that ranking file.
        ranking = pd.read_csv(ranking_path)
        # Add its feature names to the set (collected here but not used later in this script).
        all_features.update(ranking["feature"].tolist())

    # Calculate stability across all pairs of seeds.
    # Stability scores (Jaccard and Kuncheva) for Mutual Information.
    mi_metrics = calculate_pairwise_metrics(mi_sets, feature_count)
    # Stability scores for permutation importance.
    permutation_metrics = calculate_pairwise_metrics(
        permutation_sets,
        feature_count,
    )

    # Define transparent consensus thresholds.
    # A majority consensus is selected in at least 10 of 20 runs.
    # A stronger consensus is selected in at least 15 of 20 runs.
    # Dictionary that will hold the consensus feature lists per method.
    consensus = {}
    # Loop over the two methods with their rank summaries.
    for method_name, table in [
        ("mutual_information", mi_frequency),
        ("permutation_importance", permutation_frequency),
    ]:
        # The proposal specifies exactly TOP_K features per consensus subset.
        # Selection frequency is primary; average rank resolves ties.
        # Exact consensus: the 20 features with the highest selection count (ties settled by average rank), because the summary table is already sorted that way.
        exact_top_k = table.head(config.TOP_K)["feature"].tolist()
        # Store four consensus lists for this method, using selection count thresholds out of 20 seeds.
        consensus[method_name] = {
            "exact_top20": exact_top_k,
            "majority_10_of_20": table.loc[
                table["selection_count"] >= 10,
                "feature",
            ].tolist(),
            "strong_15_of_20": table.loc[
                table["selection_count"] >= 15,
                "feature",
            ].tolist(),
            "unanimous_20_of_20": table.loc[
                table["selection_count"] == 20,
                "feature",
            ].tolist(),
        }

    # Save frequency tables for thesis tables and plots.
    # Save the Mutual Information frequency table.
    mi_frequency.to_csv(
        config.STABILITY_DIR / "mutual_information_selection_frequency.csv",
        index=False,
    )
    # Save the permutation-importance frequency table.
    permutation_frequency.to_csv(
        config.STABILITY_DIR
        / "permutation_importance_selection_frequency.csv",
        index=False,
    )

    # Save the stability metrics and consensus feature lists.
    # Bundle everything into one results dictionary.
    results = {
        "feature_count": feature_count,
        "top_k": config.TOP_K,
        "seed_count": len(config.SEEDS),
        "mutual_information": mi_metrics,
        "permutation_importance": permutation_metrics,
        "consensus": consensus,
    }
    # Write the results to stability_summary.json.
    (config.STABILITY_DIR / "stability_summary.json").write_text(
        json.dumps(results, indent=2)
    )

    # Print the key results for immediate interpretation.
    # Print a header for the run.
    print("Stability analysis completed.")
    # Print the size of the candidate feature pool.
    print(f"Feature pool: {feature_count}")
    # Print k.
    print(f"Top-k: {config.TOP_K}")
    # Print the number of seeds.
    print(f"Seed count: {len(config.SEEDS)}")

    # Print a heading for MI.
    print("\nMutual Information stability:")
    # Print the MI stability numbers.
    print(json.dumps(mi_metrics, indent=2))
    # Print a heading for permutation importance.
    print("\nPermutation-importance stability:")
    # Print the permutation stability numbers.
    print(json.dumps(permutation_metrics, indent=2))

    # Print a heading for the consensus list sizes.
    print("\nConsensus feature counts:")
    # Loop over each method and its consensus lists.
    for method_name, feature_lists in consensus.items():
        # Print the method name.
        print(f"\n{method_name}:")
        # Loop over each threshold rule.
        for threshold, features in feature_lists.items():
            # Print how many features that rule selected.
            print(f"{threshold}: {len(features)} features")


# Run main() only when executed as a script.
if __name__ == "__main__":
    # Start the stability analysis.
    main()
