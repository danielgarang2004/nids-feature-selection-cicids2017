"""Evaluate consensus feature subsets on Wednesday and Friday data.

Models are trained only on the fixed Wednesday development set. They are
evaluated on the untouched Wednesday outer test set and on each cleaned Friday
dataset to measure within-day performance and cross-day generalisation.
"""

# JSON is used to read the stability results and save the feature lists.
import json
# time is used to measure prediction latency.
import time

# NumPy loads saved split indices and computes timing statistics.
import numpy as np
# pandas reads datasets and builds the results table.
import pandas as pd
# Random Forest is the classifier trained on each feature subset.
from sklearn.ensemble import RandomForestClassifier
# Import the scikit-learn metric functions used for evaluation.
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Shared paths and settings come from config.py.
import config


# Read a cleaned dataset from parquet or gzipped CSV.
def load_cleaned_file(path):
    """Load a cleaned Parquet or compressed CSV dataset."""

    # Check that the file exists.
    if path.exists():
        # Parquet file: read it with the parquet reader.
        if path.suffix == ".parquet":
            # Return the parquet data.
            return pd.read_parquet(path)
        # Otherwise treat it as a gzipped CSV and return it.
        return pd.read_csv(path, compression="gzip")

    # Stop with a clear message if the file is missing.
    raise FileNotFoundError(f"Cleaned dataset not found: {path}")


# Compute classification metrics and timing statistics for one model on one dataset.
def calculate_metrics(y_true, predictions, latency_values, row_count):
    """Calculate classification and prediction-time metrics."""

    # Confusion matrix with class order [0 benign, 1 attack]; rows are true class, columns are predicted class.
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    # Top row: benign flows correctly kept (TN) and benign flows wrongly flagged (FP).
    true_negatives, false_positives = matrix[0]
    # Bottom row: attacks missed (FN) and attacks caught (TP).
    false_negatives, true_positives = matrix[1]

    # False-positive rate measures the proportion of benign flows incorrectly
    # classified as attacks.
    # False-positive rate = FP / all benign flows (the false alarm rate).
    false_positive_rate = false_positives / (
        true_negatives + false_positives
    )

    # False-negative rate = FN / all attack flows (the miss rate).
    false_negative_rate = false_negatives / (
        false_negatives + true_positives
    )

    # Return all metrics as one dictionary (one row of the results table).
    return {
        "rows_evaluated": int(row_count),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "true_negatives": int(true_negatives),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "true_positives": int(true_positives),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "prediction_seconds_mean": float(np.mean(latency_values)),
        "prediction_seconds_std": float(
            np.std(latency_values, ddof=1)
            if len(latency_values) > 1
            else 0.0
        ),
        "prediction_rows_per_second": float(
            row_count / np.mean(latency_values)
            if np.mean(latency_values) > 0
            else 0
        ),
    }


# Train the consensus models and evaluate each on all datasets.
def main():
    """Train consensus models and evaluate them across datasets."""

    # Load the cleaned Wednesday data.
    # Path of the cleaned Wednesday parquet file.
    wednesday_path = config.PROCESSED_DIR / "Wednesday_clean.parquet"
    # If the parquet file is missing...
    if not wednesday_path.exists():
        # ...fall back to the gzipped CSV version.
        wednesday_path = config.PROCESSED_DIR / "Wednesday_clean.csv.gz"
    # Load the cleaned Wednesday data.
    wednesday = load_cleaned_file(wednesday_path)

    # Load the stability results and consensus feature lists.
    # Path of the stability summary created by 03_stability_and_consensus.py.
    stability_path = config.STABILITY_DIR / "stability_summary.json"
    # Check that it exists.
    if not stability_path.exists():
        # Stop with a message to run the stability script first.
        raise FileNotFoundError(
            "Stability summary was not found. Run 03_stability_and_consensus.py."
        )
    # Read the stability results.
    stability = json.loads(stability_path.read_text())
    # Take the consensus feature lists from them.
    consensus = stability["consensus"]

    # Use the saved fixed outer split from the 20-seed experiment.
    # Load the saved row positions of the Wednesday development set (same split as the selection step).
    development_indices = np.load(
        config.SPLITS_DIR / "outer_development_indices.npy"
    )
    # Load the saved row positions of the fixed outer test set.
    outer_test_indices = np.load(
        config.SPLITS_DIR / "outer_test_indices.npy"
    )

    # Separate Wednesday predictors and target.
    # All columns except the target are predictors.
    feature_columns = [
        column for column in wednesday.columns if column != "target"
    ]
    # Wednesday feature matrix.
    X_wednesday = wednesday[feature_columns]
    # Wednesday binary target (0 benign, 1 attack).
    y_wednesday = wednesday["target"].astype("int8")

    # Development features: the only rows used to train models.
    X_development = X_wednesday.iloc[development_indices]
    # Development target.
    y_development = y_wednesday.iloc[development_indices]
    # Outer test features: held out from both selection and training.
    X_outer_test = X_wednesday.iloc[outer_test_indices]
    # Outer test target.
    y_outer_test = y_wednesday.iloc[outer_test_indices]

    # Evaluate exactly 20 consensus features for each method, as specified in
    # the proposal, plus the full 66-feature baseline.
    # Three feature-set conditions: MI consensus, permutation consensus, and all features as the baseline.
    conditions = {
        "mutual_information_consensus": consensus[
            "mutual_information"
        ]["exact_top20"],
        "permutation_importance_consensus": consensus[
            "permutation_importance"
        ]["exact_top20"],
        "full_feature_baseline": feature_columns,
    }

    # Load Friday files separately. No Friday file is combined with another.
    # Dictionary of evaluation datasets, starting with the Wednesday outer test set.
    evaluation_datasets = {
        "wednesday_outer_test": (X_outer_test, y_outer_test),
    }
    # Paths of the three cleaned Friday files (morning, DDoS, PortScan), evaluated separately.
    friday_paths = {
        "friday_morning": config.PROCESSED_DIR / "friday_morning_clean.parquet",
        "friday_ddos": config.PROCESSED_DIR / "friday_ddos_clean.parquet",
        "friday_portscan": (
            config.PROCESSED_DIR / "friday_portscan_clean.parquet"
        ),
    }
    # Loop over the Friday files.
    for dataset_name, parquet_path in friday_paths.items():
        # If the parquet version exists...
        if parquet_path.exists():
            # ...load it.
            friday = load_cleaned_file(parquet_path)
        else:
            # Otherwise build the gzipped CSV path with the same name.
            csv_path = parquet_path.with_suffix(".csv.gz")
            # Load the CSV version.
            friday = load_cleaned_file(csv_path)
        # Store the Friday features (same columns as Wednesday) and the target as a pair.
        evaluation_datasets[dataset_name] = (
            friday[feature_columns],
            friday["target"].astype("int8"),
        )

    # List that collects one metrics row per condition and dataset.
    all_results = []

    # Train each model on Wednesday development data only.
    # Loop over the three feature-set conditions.
    for condition_name, selected_features in conditions.items():
        # Print progress.
        print(
            f"Training {condition_name} "
            f"({len(selected_features)} features)..."
        )

        # Create a Random Forest (config.RANDOM_FOREST_TREES trees, balanced class weights, fixed seed config.OUTER_TEST_SEED).
        model = RandomForestClassifier(
            n_estimators=config.RANDOM_FOREST_TREES,
            random_state=config.OUTER_TEST_SEED,
            n_jobs=-1,
            class_weight="balanced",
        )
        # Train it on the Wednesday development rows, using only this condition's features.
        model.fit(X_development[selected_features], y_development)

        # Evaluate the same trained model on every evaluation dataset.
        # Loop over every evaluation dataset (Wednesday outer test and the Friday files).
        for dataset_name, (X_eval, y_eval) in evaluation_datasets.items():
            # Repeat prediction timing so the saved output includes mean and
            # standard deviation of inference latency.
            # Will hold the predictions of the first timing run.
            predictions = None
            # List of prediction times for the repeated runs.
            latency_values = []
            # Repeat prediction 5 times to get a mean and spread of prediction time.
            for _ in range(5):
                # Start the timer.
                start_time = time.perf_counter()
                # Predict on the evaluation rows using this condition's features.
                current_predictions = model.predict(
                    X_eval[selected_features]
                )
                # Record how long the prediction took.
                latency_values.append(time.perf_counter() - start_time)
                # Only keep the predictions from the first run.
                if predictions is None:
                    # Save them for the metric calculation.
                    predictions = current_predictions

            # Compute all metrics from the first run's predictions and the timing list.
            metrics = calculate_metrics(
                y_eval,
                predictions,
                latency_values,
                len(y_eval),
            )
            # Add the condition name, feature count and dataset name to the metrics row.
            metrics.update(
                {
                    "condition": condition_name,
                    "feature_count": len(selected_features),
                    "dataset": dataset_name,
                }
            )
            # Add this row to the results list.
            all_results.append(metrics)

    # Save a flat table suitable for thesis tables and plots.
    # Turn the list of rows into a table.
    results_table = pd.DataFrame(all_results)
    # Save the table as CSV for thesis tables and plots.
    results_table.to_csv(
        config.EVALUATION_DIR / "consensus_model_evaluation.csv",
        index=False,
    )

    # Save the exact feature lists used in the evaluation.
    # Save which features each condition used.
    (config.EVALUATION_DIR / "evaluated_feature_sets.json").write_text(
        json.dumps(conditions, indent=2)
    )

    # Print a completion message.
    print("\nEvaluation completed.")
    # Print the main columns of the results table.
    print(
        results_table[
            [
                "dataset",
                "condition",
                "feature_count",
                "balanced_accuracy",
                "false_positive_rate",
                "false_negative_rate",
                "precision",
                "recall",
                "f1",
            ]
        ].to_string(index=False)
    )


# Run main() only when executed as a script.
if __name__ == "__main__":
    # Start the evaluation.
    main()
