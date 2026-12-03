"""Run the 20-seed feature-selection stability experiment.

The experiment uses a fixed outer Wednesday test set. The outer test rows are
never used for feature selection. The remaining development rows are split
again for each seed so that Mutual Information and permutation importance use
the same inner split for that seed.
"""

# JSON is used to save run metadata.
import json

# NumPy supplies index arrays and rank numbers.
import numpy as np
# pandas holds the data and the ranking tables.
import pandas as pd
# Random Forest is the model used to compute permutation importance.
from sklearn.ensemble import RandomForestClassifier
# Mutual Information is the filter-style scoring method.
from sklearn.feature_selection import mutual_info_classif
# Permutation importance is the model-based scoring method.
from sklearn.inspection import permutation_importance
# train_test_split makes the stratified outer and inner splits.
from sklearn.model_selection import train_test_split

# Shared paths and experiment settings (seeds, sizes) come from config.py.
import config


# Load the cleaned Wednesday table produced by 01_clean_data.py.
def load_cleaned_wednesday():
    """Load the cleaned Wednesday file in either supported format."""

    # Preferred input: the parquet file.
    parquet_path = config.PROCESSED_DIR / "Wednesday_clean.parquet"
    # Fallback input: a gzipped CSV version of the same table.
    csv_path = config.PROCESSED_DIR / "Wednesday_clean.csv.gz"

    # Use the parquet file if it exists.
    if parquet_path.exists():
        # Read and return it.
        return pd.read_parquet(parquet_path)
    # Otherwise use the CSV fallback if it exists.
    if csv_path.exists():
        # Read and return the gzipped CSV.
        return pd.read_csv(csv_path, compression="gzip")

    # Neither file exists, so stop with a message telling the user to run the cleaning script first.
    raise FileNotFoundError(
        "No cleaned Wednesday file was found. Run 01_clean_data.py first."
    )


# Produce the Mutual Information and permutation-importance rankings for one seed.
def rank_features_for_seed(X_development, y_development, seed):
    """Create MI and permutation-importance rankings for one seed."""

    # Split only the development data. The fixed outer test set is not used.
    # Stratified inner split of the development data (config.INNER_VALIDATION_SIZE = 0.20) with this seed; keeps the class ratio in both parts.
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=config.INNER_VALIDATION_SIZE,
        stratify=y_development,
        random_state=seed,
    )

    # Use a fixed-size sample for Mutual Information when the data is large.
    # Cap the Mutual Information sample at config.MI_SAMPLE_SIZE (100,000) rows because MI is slow on large data.
    mi_sample_size = min(config.MI_SAMPLE_SIZE, len(X_fit))
    # Randomly pick that many rows from the inner fitting part (seeded for reproducibility).
    mi_indices = X_fit.sample(
        n=mi_sample_size,
        random_state=seed,
    ).index

    # Calculate Mutual Information using only the inner fitting data.
    # Estimate Mutual Information between each feature and the target on the sampled fitting rows only.
    mi_scores = mutual_info_classif(
        X_fit.loc[mi_indices],
        y_fit.loc[mi_indices],
        random_state=seed,
    )
    # Build the MI ranking table: one row per feature with its score.
    mi_ranking = (
        pd.DataFrame(
            {
                "feature": X_development.columns,
                "score": mi_scores,
            }
        )
        # Order from highest to lowest score; ties are broken alphabetically by feature name so the order is deterministic.
        .sort_values(["score", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    # Add the rank number (1 = most informative feature).
    mi_ranking["rank"] = np.arange(1, len(mi_ranking) + 1)

    # Train a Random Forest only on the inner fitting data.
    # Create a Random Forest (config.RANDOM_FOREST_TREES = 50 trees) whose importance will be measured; class_weight="balanced" counters the benign/attack imbalance.
    selector_model = RandomForestClassifier(
        n_estimators=config.RANDOM_FOREST_TREES,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced",
    )
    # Train that forest on the inner fitting data only (never the outer test set).
    selector_model.fit(X_fit, y_fit)

    # Use a fixed validation sample for reproducible permutation importance.
    # Cap the validation sample used for permutation importance at config.PERMUTATION_VALIDATION_SIZE (20,000) rows.
    validation_sample_size = min(
        config.PERMUTATION_VALIDATION_SIZE,
        len(X_validation),
    )
    # Randomly pick that many validation rows (seeded).
    validation_indices = X_validation.sample(
        n=validation_sample_size,
        random_state=seed,
    ).index

    # Measure the balanced-accuracy decrease after shuffling each feature.
    # Shuffle each feature in turn and record how much balanced accuracy drops, repeated config.PERMUTATION_REPEATS (5) times.
    permutation = permutation_importance(
        selector_model,
        X_validation.loc[validation_indices],
        y_validation.loc[validation_indices],
        scoring="balanced_accuracy",
        n_repeats=config.PERMUTATION_REPEATS,
        random_state=seed,
        n_jobs=-1,
    )
    # Build the permutation-importance ranking table with mean and standard deviation of the drop per feature.
    permutation_ranking = (
        pd.DataFrame(
            {
                "feature": X_development.columns,
                "score": permutation.importances_mean,
                "score_std": permutation.importances_std,
            }
        )
        .sort_values(["score", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    # Add the rank number (1 = biggest accuracy drop when shuffled).
    permutation_ranking["rank"] = np.arange(
        1,
        len(permutation_ranking) + 1,
    )

    # Return both rankings and the number of validation rows actually used.
    return mi_ranking, permutation_ranking, validation_sample_size


# Run the whole experiment for every seed.
def main():
    """Run all 20 seeds and save rankings, splits, and metadata."""

    # Load the cleaned Wednesday dataset.
    # Load the cleaned Wednesday data.
    data = load_cleaned_wednesday()
    # List all columns except the target as features.
    feature_columns = [
        column for column in data.columns if column != "target"
    ]
    # Feature matrix.
    X = data[feature_columns]
    # Binary target (0 benign, 1 attack) stored compactly as int8.
    y = data["target"].astype("int8")

    # Create one fixed outer test set before any feature selection.
    # Row positions 0..n-1, used to split by position.
    all_indices = np.arange(len(data))
    # Fixed outer split: development rows versus outer test rows, stratified by class, using config.OUTER_TEST_SEED so it never changes between seeds.
    development_indices, outer_test_indices = train_test_split(
        all_indices,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.OUTER_TEST_SEED,
    )

    # Save the fixed split so every later script can reuse exactly these rows.
    # Save the development row positions so later scripts reuse exactly the same split.
    np.save(
        config.SPLITS_DIR / "outer_development_indices.npy",
        development_indices,
    )
    # Save the outer test row positions in the same way.
    np.save(
        config.SPLITS_DIR / "outer_test_indices.npy",
        outer_test_indices,
    )

    # Feature rows of the development set (selection happens only here).
    X_development = X.iloc[development_indices]
    # Target values of the development set.
    y_development = y.iloc[development_indices]

    # Collect settings and row counts so the run can be reproduced and audited.
    metadata = {
        "rows": int(len(data)),
        "feature_count": len(feature_columns),
        "outer_test_seed": config.OUTER_TEST_SEED,
        "outer_test_size": config.TEST_SIZE,
        "development_rows": int(len(development_indices)),
        "outer_test_rows": int(len(outer_test_indices)),
        "seeds": config.SEEDS,
        "top_k": config.TOP_K,
        "inner_validation_size": config.INNER_VALIDATION_SIZE,
        "permutation_validation_limit": (
            config.PERMUTATION_VALIDATION_SIZE
        ),
        "permutation_repeats": config.PERMUTATION_REPEATS,
    }
    # Write the metadata to a JSON file in the rankings folder.
    (config.RANKINGS_DIR / "20_seed_experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    # Run the same two selection methods for every requested seed.
    # Repeat the whole selection procedure for each of the 20 seeds in config.SEEDS.
    for seed in config.SEEDS:
        # Print progress.
        print(f"Running seed {seed}...")

        # Get both rankings for this seed.
        mi_ranking, permutation_ranking, validation_rows = (
            rank_features_for_seed(X_development, y_development, seed)
        )

        # Add the seed to every row so rankings can be combined later.
        # Tag every MI row with its seed so rankings from different seeds can be stacked later.
        mi_ranking.insert(0, "seed", seed)
        # Tag every permutation row with its seed.
        permutation_ranking.insert(0, "seed", seed)

        # Save the complete ranking for auditability and stability analysis.
        # Save this seed's MI ranking as a CSV (kept for audit and stability analysis).
        mi_ranking.to_csv(
            config.RANKINGS_DIR
            / f"seed_{seed}_mutual_information.csv",
            index=False,
        )
        # Save this seed's permutation-importance ranking as a CSV.
        permutation_ranking.to_csv(
            config.RANKINGS_DIR
            / f"seed_{seed}_permutation_importance.csv",
            index=False,
        )

        # Save a compact record of the split sizes used for this seed.
        # Record how many rows each split used for this seed.
        split_record = {
            "seed": seed,
            "development_rows": int(len(development_indices)),
            "inner_fit_rows": int(
                round(
                    len(development_indices)
                    * (1 - config.INNER_VALIDATION_SIZE)
                )
            ),
            "inner_validation_sample_rows": int(validation_rows),
            "outer_test_rows": int(len(outer_test_indices)),
        }
        # Write that split record as JSON.
        (config.SPLITS_DIR / f"seed_{seed}_metadata.json").write_text(
            json.dumps(split_record, indent=2)
        )

    # Print a completion message.
    print("\n20-seed feature-selection experiment completed.")
    # Print the first and last seed run.
    print(f"Seeds completed: {config.SEEDS[0]} to {config.SEEDS[-1]}")
    # Print development set size.
    print(f"Development rows: {len(development_indices):,}")
    # Print fixed outer test set size.
    print(f"Fixed outer test rows: {len(outer_test_indices):,}")
    # Print how many candidate features were ranked.
    print(f"Candidate features: {len(feature_columns)}")
    # Print where rankings were saved.
    print(f"Rankings saved in: {config.RANKINGS_DIR}")


# Run main() only when executed as a script.
if __name__ == "__main__":
    # Start the experiment.
    main()
