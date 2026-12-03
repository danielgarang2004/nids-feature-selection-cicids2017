"""Run the Destination Port sensitivity analysis.

The main experiment excludes Destination Port. This separate analysis keeps
the main consensus feature lists unchanged and adds Destination Port to each
model condition. This isolates the effect of retaining the port feature.

No Friday data is used to select features or make preprocessing decisions.
"""

# JSON is used to read the saved constant-column list and stability summary.
import json

# NumPy is used for infinity values and loading split indices.
import numpy as np
# pandas does the cleaning and holds results.
import pandas as pd
# Random Forest is the classifier.
from sklearn.ensemble import RandomForestClassifier
# Import the metric functions used below.
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

# Shared paths and settings come from config.py.
import config


# Clean one raw CSV with the same steps as 01_clean_data.py but keep Destination Port as a feature.
def load_and_clean_with_port(path, constant_columns=None):
    """Clean one raw CSV while retaining Destination Port."""

    # Read the raw file without modifying it.
    # Read the raw CSV (low_memory=False avoids mixed-type guessing).
    raw = pd.read_csv(path, low_memory=False)
    # Strip stray spaces from the column names.
    raw.columns = [str(column).strip() for column in raw.columns]

    # Remove the duplicated header-length column used in the main cleaning.
    # Drop the duplicated header-length column, as in the main cleaning.
    raw = raw.drop(
        columns=[
            column
            for column in config.DUPLICATE_COLUMNS
            if column in raw.columns
        ],
        errors="ignore",
    )

    # Convert every model column to numeric values.
    # Clean the label text.
    labels = raw["Label"].astype(str).str.strip()
    # Binary target: 0 = BENIGN, 1 = any attack.
    target = (labels.str.upper() != "BENIGN").astype("int8")
    # Every column except Label is a candidate feature.
    feature_columns = [
        column for column in raw.columns if column != "Label"
    ]
    # Force all features to numeric; unparseable values become NaN.
    features = raw[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # Apply the same invalid-value rule as the main experiment.
    # Turn infinities into NaN.
    features = features.replace([np.inf, -np.inf], np.nan)
    # Flag rows with any NaN.
    invalid_rows = features.isna().any(axis=1)
    # Drop those invalid rows from the features.
    features = features.loc[~invalid_rows].reset_index(drop=True)
    # Drop the same rows from the target.
    target = target.loc[~invalid_rows].reset_index(drop=True)

    # Remove conflicting feature vectors using the same procedure as the
    # main cleaning script, before removing any model features.
    # Hash every feature vector (including Destination Port here) to find identical vectors.
    feature_hash = pd.util.hash_pandas_object(
        features,
        index=False,
    ).astype("uint64")
    # Count distinct labels for each hash.
    label_counts = pd.DataFrame(
        {
            "hash": feature_hash,
            "target": target,
        }
    ).groupby("hash")["target"].nunique()
    # Hashes whose identical vectors carry both labels.
    conflict_hashes = set(label_counts[label_counts > 1].index.tolist())
    # Mark the rows with those conflicting hashes.
    conflict_mask = feature_hash.isin(conflict_hashes)
    # Remove conflicting rows from the features.
    features = features.loc[~conflict_mask].reset_index(drop=True)
    # Remove them from the target.
    target = target.loc[~conflict_mask].reset_index(drop=True)
    # Remove them from the hash series to keep alignment.
    feature_hash = feature_hash.loc[~conflict_mask].reset_index(drop=True)

    # Remove exact duplicate records using the full feature vector.
    # Mark repeated copies of identical feature vectors (first copy kept).
    duplicate_mask = feature_hash.duplicated(keep="first")
    # Drop the duplicates from the features.
    features = features.loc[~duplicate_mask].reset_index(drop=True)
    # Drop the duplicates from the target.
    target = target.loc[~duplicate_mask].reset_index(drop=True)

    # Use the constant-column list derived from Wednesday main cleaning.
    # If no constant-column list was supplied, work it out from this file.
    if constant_columns is None:
        # Take the features without the excluded columns (note Destination Port is part of EXCLUDE_COLUMNS in config, so it is not tested for being constant here).
        candidate = features.drop(
            columns=[
                column
                for column in config.EXCLUDE_COLUMNS
                if column in features.columns
            ],
            errors="ignore",
        )
        # List of columns with at most one distinct value.
        constant_columns = [
            column
            for column in candidate.columns
            if candidate[column].nunique(dropna=False) <= 1
        ]

    # Remove the same constant columns, but deliberately retain Destination
    # Port for this sensitivity branch.
    # Drop the constant columns but keep Destination Port.
    output = features.drop(
        columns=[
            column
            for column in constant_columns
            if column in features.columns
        ],
        errors="ignore",
    )
    # Attach the binary target as a column called "target".
    output["target"] = target.to_numpy()
    # Return the cleaned table and the constant-column list.
    return output, constant_columns


# Compute confusion-matrix counts and classification metrics.
def calculate_metrics(y_true, predictions):
    """Calculate the main classification metrics."""

    # True negatives: benign predicted benign.
    true_negative = int(((y_true == 0) & (predictions == 0)).sum())
    # False positives: benign predicted attack.
    false_positive = int(((y_true == 0) & (predictions == 1)).sum())
    # False negatives: attack predicted benign.
    false_negative = int(((y_true == 1) & (predictions == 0)).sum())
    # True positives: attack predicted attack.
    true_positive = int(((y_true == 1) & (predictions == 1)).sum())

    # Return all metrics as a dictionary (one result row).
    return {
        "true_negatives": true_negative,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "true_positives": true_positive,
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            predictions,
        ),
        "false_positive_rate": false_positive / (
            true_negative + false_positive
        ),
        "false_negative_rate": false_negative / (
            false_negative + true_positive
        ),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(y_true, predictions, zero_division=0),
    }


# Run the sensitivity analysis: same consensus features plus Destination Port.
def main():
    """Prepare port-retaining data and evaluate the sensitivity branch."""

    # Read the constant-column policy derived from Wednesday.
    # Load the constant-column list saved by 01_clean_data.py so this branch drops the same columns.
    constant_columns = json.loads(
        config.CONSTANT_COLUMNS_FILE.read_text()
    )

    # Clean Wednesday while retaining Destination Port.
    # Clean Wednesday while keeping Destination Port.
    wednesday, _ = load_and_clean_with_port(
        config.RAW_DIR / config.WEDNESDAY_FILE,
        constant_columns=constant_columns,
    )

    # Confirm that the sensitivity data has the same row order and count as
    # the main cleaned Wednesday data before reusing the saved outer indices.
    # Path of the main cleaned Wednesday file.
    main_wednesday_path = config.PROCESSED_DIR / "Wednesday_clean.parquet"
    # Read it to compare its size with the port-retaining version.
    main_wednesday = pd.read_parquet(main_wednesday_path)
    # Check the row counts match, since the saved split indices are row positions.
    if len(wednesday) != len(main_wednesday):
        # Stop with an error if they differ because the saved indices would then point at wrong rows.
        raise ValueError(
            "Port sensitivity Wednesday row count differs from the main "
            "cleaned Wednesday file; saved outer indices cannot be reused."
        )

    # The main consensus lists are reused unchanged. Destination Port is
    # added to each condition only for this sensitivity analysis.
    # Load the stability summary with the consensus lists.
    stability = json.loads(
        (config.STABILITY_DIR / "stability_summary.json").read_text()
    )
    # Names of all features in the main cleaned data (without Destination Port).
    main_feature_columns = [
        column for column in main_wednesday.columns if column != "target"
    ]
    # Three conditions: the two exact-20 consensus lists and the full baseline, each with Destination Port added.
    conditions = {
        "mutual_information_consensus_plus_port": stability[
            "consensus"
        ]["mutual_information"]["exact_top20"] + ["Destination Port"],
        "permutation_importance_consensus_plus_port": stability[
            "consensus"
        ]["permutation_importance"]["exact_top20"] + ["Destination Port"],
        "full_feature_baseline_plus_port": main_feature_columns
        + ["Destination Port"],
    }

    # Load the fixed outer Wednesday indices created in the main experiment.
    # Load the saved development-set row positions.
    development_indices = np.load(
        config.SPLITS_DIR / "outer_development_indices.npy"
    )
    # Load the saved outer-test row positions.
    outer_test_indices = np.load(
        config.SPLITS_DIR / "outer_test_indices.npy"
    )

    # Load Friday data separately using the same port-retaining policy.
    # Dictionary that will hold the cleaned Friday tables.
    friday_data = {}
    # Loop over the three Friday files.
    for dataset_name, filename in config.FRIDAY_FILES.items():
        # Clean this Friday file keeping Destination Port.
        cleaned, _ = load_and_clean_with_port(
            config.RAW_DIR / filename,
            constant_columns=constant_columns,
        )
        # Store it under its dataset name.
        friday_data[dataset_name] = cleaned

    # Use the same fixed Random Forest seed as the main final evaluation.
    # Random Forest seed: the same as the main final evaluation (config.OUTER_TEST_SEED).
    model_seed = config.OUTER_TEST_SEED
    # List that collects one metrics row per condition and dataset.
    results = []

    # Loop over the three conditions.
    for condition_name, selected_features in conditions.items():
        # Print progress.
        print(
            f"Training {condition_name} "
            f"({len(selected_features)} features)..."
        )

        # Create a Random Forest with the shared seed and settings (balanced class weights).
        model = RandomForestClassifier(
            n_estimators=config.RANDOM_FOREST_TREES,
            random_state=model_seed,
            n_jobs=-1,
            class_weight="balanced",
        )
        # Train it on the Wednesday development rows with this condition's features.
        model.fit(
            wednesday.iloc[development_indices][selected_features],
            wednesday.iloc[development_indices]["target"],
        )

        # Datasets to evaluate: Wednesday outer test plus the Friday files.
        evaluation_data = {
            "wednesday_outer_test": wednesday.iloc[outer_test_indices],
            **friday_data,
        }

        # Loop over each evaluation dataset.
        for dataset_name, dataset in evaluation_data.items():
            # Predict using this condition's features.
            predictions = model.predict(dataset[selected_features])
            # Compute metrics against the true target.
            metrics = calculate_metrics(
                dataset["target"],
                predictions,
            )
            # Add dataset, condition, feature count and seed to the metrics row.
            metrics.update(
                {
                    "dataset": dataset_name,
                    "condition": condition_name,
                    "feature_count": len(selected_features),
                    "model_seed": model_seed,
                }
            )
            # Add the row to the results list.
            results.append(metrics)

    # Turn the results list into a table.
    results_table = pd.DataFrame(results)
    # Path of the output CSV.
    output_path = (
        config.EVALUATION_DIR
        / "destination_port_sensitivity.csv"
    )
    # Save the table without an index column.
    results_table.to_csv(output_path, index=False)

    # Print a completion message.
    print("\nDestination Port sensitivity analysis completed.")
    # Print where the table was saved.
    print(f"Saved: {output_path}")
    # Print the key columns of the table.
    print(
        results_table[
            [
                "dataset",
                "condition",
                "feature_count",
                "balanced_accuracy",
                "false_positive_rate",
                "false_negative_rate",
                "recall",
                "precision",
                "f1",
            ]
        ].to_string(index=False)
    )


# Run main() only when executed as a script.
if __name__ == "__main__":
    # Start the sensitivity analysis.
    main()
