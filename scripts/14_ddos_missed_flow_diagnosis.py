"""Diagnose why Friday DDoS recall stops near 63.5%.
Decision rule: model.predict() (changed 2026-10-09 from probability >= 0.5, to match every other script).

Trains the MI-20 model (RF seed 2026, same settings as script 04) and describes the DDoS attack
flows it MISSES versus those it CATCHES. Checks (all descriptive; none proves a cause):
  1. recall by bins of Total Backward Packets, Total Fwd Packets and Flow Duration
     (flows with no backward packets look like failed or one-way connections, cf. Engelen et al. 2021);
  2. the share of missed vs caught flows that have an EXACT 66-feature duplicate among Wednesday
     BENIGN development flows;
  3. the model's attack probability for missed flows (near 0 = confidently benign);
  4. median feature values of missed vs caught flows (selected features) and of Wednesday benign flows.
Outputs (outputs/evaluation/ddos_diagnosis_*.csv, ddos_diagnosis_summary.json) and
outputs/figures/ddos_recall_by_bin.png.
"""
# json reads the saved feature sets and writes the summary file
import json
# numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# matplotlib imported first so the backend can be chosen
import matplotlib
# Non-interactive "Agg" backend: figures are saved to file
matplotlib.use("Agg")
# pyplot plotting interface
import matplotlib.pyplot as plt
# Random Forest is the model whose missed DDoS flows are diagnosed
from sklearn.ensemble import RandomForestClassifier
# Project config (paths, tree count, outer-test seed)
import config

# Features whose deciles are used to check where in the value range the model misses attacks
BIN_FEATURES = ["Total Backward Packets", "Total Fwd Packets", "Flow Duration"]
# Features whose median values are compared between missed, caught and Wednesday benign flows
COMPARE = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Packets/s", "Packet Length Mean",
           "Bwd Packet Length Mean", "Fwd IAT Mean", "Init_Win_bytes_forward", "Init_Win_bytes_backward"]


# Helper that loads a data file stored as parquet or gzip CSV
def load(path):
    # Check whether the file exists
    if path.exists():
        # Read parquet if it is a parquet file, otherwise a gzip CSV
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, compression="gzip")
    # Fallback: read the .csv.gz version of the same name
    return pd.read_csv(path.with_suffix(".csv.gz"), compression="gzip")


# Fingerprint each row so identical feature vectors can be detected
def row_hash(df):
    # Round values to 6 decimals first (so tiny float differences do not hide duplicates) and hash each row, ignoring the index
    return pd.util.hash_pandas_object(df.round(6), index=False)


# Main routine for the diagnosis
def main():
    # Load cleaned Wednesday data (training source)
    wed = load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # The 66 feature names (all columns except the label)
    feats = [c for c in wed.columns if c != "target"]
    # Row positions of the Wednesday development set (training rows)
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # Read the feature sets that were evaluated in the main experiment
    sets = json.loads((config.EVALUATION_DIR / "evaluated_feature_sets.json").read_text())
    # Use the mutual-information consensus top-20 subset (the "MI-20" model)
    cols = sets["mutual_information_consensus"]
    # Training features and labels from the development rows only
    Xd, yd = wed[feats].iloc[dev], wed["target"].astype("int8").iloc[dev]
    # Build the Random Forest with project tree count, outer-test seed 2026, all cores and balanced class weights, then train it on the MI-20 features
    model = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=config.OUTER_TEST_SEED,
                                   n_jobs=-1, class_weight="balanced").fit(Xd[cols], yd)
    # Load the cleaned Friday DDoS data
    ddos = load(config.PROCESSED_DIR / "friday_ddos_clean.parquet")
    # Keep only the attack flows (label 1); copy so new columns can be added safely
    att = ddos[ddos["target"] == 1].copy()
    # Model's probability that each attack flow is an attack (column 1 = attack class)
    att["attack_prob"] = model.predict_proba(att[cols])[:, 1]
    # True when the model predicts attack, i.e. the flow is caught; same decision rule as all evaluation scripts
    att["caught"] = model.predict(att[cols]) == 1   # same decision rule as every evaluation script
    # n = number of DDoS attack flows, caught = how many were detected
    n, caught = len(att), int(att["caught"].sum())

    # Set of fingerprints of Wednesday BENIGN development rows
    benign_hashes = set(row_hash(Xd[yd == 0][feats]).tolist())
    # Flag each attack flow that has an exact duplicate among Wednesday benign flows (identical feature values to a benign training flow)
    att["dup_of_wed_benign"] = row_hash(att[feats]).isin(benign_hashes).values

    # Collect the main diagnostic numbers into one dictionary: counts, recall, duplicate shares, probability quantiles and zero-backward-packet shares
    summary = {"ddos_attack_flows": n, "caught": caught, "missed": n - caught, "recall": caught / n,
               "share_missed_with_exact_wed_benign_duplicate": float(att.loc[~att.caught, "dup_of_wed_benign"].mean()),
               "share_caught_with_exact_wed_benign_duplicate": float(att.loc[att.caught, "dup_of_wed_benign"].mean()),
               "missed_attack_prob_quantiles": att.loc[~att.caught, "attack_prob"].quantile([.1, .5, .9]).round(4).to_dict(),
               "missed_with_zero_backward_packets": float((att.loc[~att.caught, "Total Backward Packets"] == 0).mean()),
               "caught_with_zero_backward_packets": float((att.loc[att.caught, "Total Backward Packets"] == 0).mean())}
    # Make sure the output folder exists
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    # Write the summary dictionary to a JSON file
    (config.EVALUATION_DIR / "ddos_diagnosis_summary.json").write_text(json.dumps(summary, indent=2))

    # Will hold decile tables for each binning feature
    rows = []
    # Loop over the three binning features
    for f in BIN_FEATURES:
        # Try block: qcut can fail if the values cannot be split into 10 bins
        try:
            # Split attack flows into 10 equal-sized groups (deciles) by ranking the feature first; ties are broken by order of appearance so bins are equal
            b = pd.qcut(att[f].rank(method="first"), 10, labels=False)
        # If qcut raises ValueError the feature cannot be binned
        except ValueError:
            # Skip this feature
            continue
        # For each decile compute the number of flows, recall, and the lowest and highest feature value
        g = att.groupby(b).agg(n=("caught", "size"), recall=("caught", "mean"), lo=(f, "min"), hi=(f, "max")).reset_index(drop=True)
        # Add feature name and decile number columns (1 to 10), then store the table (two statements on one line plus the append)
        g.insert(0, "feature", f); g.insert(1, "decile", range(1, len(g) + 1)); rows.append(g)
    # Combine all decile tables and save them (two statements on one line)
    bins = pd.concat(rows); bins.to_csv(config.EVALUATION_DIR / "ddos_diagnosis_recall_by_decile.csv", index=False)

    # Wednesday benign development rows, as the reference group
    wb = Xd[yd == 0]
    # Table of median feature values for missed flows, caught flows and Wednesday benign flows
    comp = pd.DataFrame({"missed_median": att.loc[~att.caught, COMPARE].median(), "caught_median": att.loc[att.caught, COMPARE].median(),
                         "wednesday_benign_median": wb[COMPARE].median()})
    # Save the median comparison
    comp.to_csv(config.EVALUATION_DIR / "ddos_diagnosis_feature_medians.csv")

    # Clean white-grid plotting style
    plt.style.use("seaborn-v0_8-whitegrid")
    # One panel per binning feature, sharing the y-axis
    fig, axes = plt.subplots(1, len(BIN_FEATURES), figsize=(12, 3.8), sharey=True)
    # Loop over the panels and their features (atleast_1d keeps this working even for a single axis)
    for ax, f in zip(np.atleast_1d(axes), BIN_FEATURES):
        # Decile rows for this feature
        d = bins[bins.feature == f]
        # Bar chart of recall (in %) per decile and a panel title (two statements on one line)
        ax.bar(d.decile, d.recall * 100, color="#20808D"); ax.set_title(f"by decile of\n{f}", fontsize=10)
        # X-axis label and hide top and right borders (two statements on one line)
        ax.set_xlabel("Decile (1 = lowest values)"); ax.spines[["top", "right"]].set_visible(False)
    # Y-axis label on the first panel
    np.atleast_1d(axes)[0].set_ylabel("DDoS attack recall (%), MI-20, seed 2026")
    # Adjust spacing and save the figure at 200 dpi (two statements on one line)
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "ddos_recall_by_bin.png", dpi=200)
    # Print the summary as JSON and the rounded median table (two statements on one line)
    print(json.dumps(summary, indent=2)); print(comp.round(3).to_string())


# Run main() only when the script is executed directly
if __name__ == "__main__":
    # Start the diagnosis
    main()
