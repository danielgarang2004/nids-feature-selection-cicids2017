"""Step 3b: quantify the one-way-flow (zero backward packets) explanation for the DDoS recall ceiling.
Decision rule: model.predict() (changed 2026-10-09 from probability >= 0.5, to match every other script).

Descriptive only. Prints and saves:
  1. Share of flows with Total Backward Packets == 0 in Wednesday development BENIGN vs ATTACK flows
     (what the model saw in training), and in Friday DDoS file BENIGN vs ATTACK flows.
  2. MI-20 model (RF seed 2026, same settings as script 14) DDoS recall on ALL attack flows,
     on attack flows WITH replies (backward packets > 0) and on one-way attack flows (== 0).
  3. Friday benign false-alarm rate for the same two groups (one-way vs with replies).
Output: outputs/evaluation/one_way_flow_check.json and .csv
"""
# json writes the result dictionary and reads the saved feature sets
import json
# numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# Random Forest is the model being diagnosed
from sklearn.ensemble import RandomForestClassifier
# Project config
import config

# Column name of the feature "Total Backward Packets"; zero means a one-way flow with no reply
BWD = "Total Backward Packets"


# Helper that loads a data file stored as parquet or gzip CSV
def load(path):
    # Check whether the file exists
    if path.exists():
        # Read parquet or gzip CSV depending on the file type
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, compression="gzip")
    # Fallback: read the .csv.gz version
    return pd.read_csv(path.with_suffix(".csv.gz"), compression="gzip")


# Main routine
def main():
    # Load the cleaned Wednesday data (training source)
    wed = load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # The 66 feature names
    feats = [c for c in wed.columns if c != "target"]
    # Row positions of the Wednesday development set
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # Read the saved evaluated feature sets
    sets = json.loads((config.EVALUATION_DIR / "evaluated_feature_sets.json").read_text())
    # Use the mutual-information consensus top-20 (MI-20)
    cols = sets["mutual_information_consensus"]
    # Training features and labels from the development rows only
    Xd, yd = wed[feats].iloc[dev], wed["target"].astype("int8").iloc[dev]
    # Random Forest with project tree count, outer-test seed 2026, all cores, balanced class weights, trained on the MI-20 columns
    model = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=config.OUTER_TEST_SEED,
                                   n_jobs=-1, class_weight="balanced").fit(Xd[cols], yd)
    # Load the cleaned Friday DDoS file
    ddos = load(config.PROCESSED_DIR / "friday_ddos_clean.parquet")
    # Add a True/False column: whether the model predicts attack for each flow
    ddos["pred"] = (model.predict(ddos[cols]) == 1)   # same decision rule as every evaluation script

    # out is the results dictionary; rows is a list for the CSV output (two statements on one line)
    out, rows = {}, []
    # 1. share of one-way flows
    # Loop over Wednesday development benign and attack groups (boolean masks on the labels)
    for name, X, y in [("wednesday_dev_benign", Xd, yd == 0), ("wednesday_dev_attack", Xd, yd == 1)]:
        # Backward packet counts of the flows in this group
        s = X.loc[y.values, BWD]
        # Record group size and the share of flows with zero backward packets (two statements on one line)
        out[f"{name}_n"] = int(len(s)); out[f"{name}_share_zero_backward"] = float((s == 0).mean())
        # Add the same numbers to the rows for the CSV
        rows.append((name, len(s), float((s == 0).mean())))
    # Repeat for the Friday DDoS file benign and attack flows
    for name, d in [("friday_ddos_file_benign", ddos[ddos.target == 0]), ("friday_ddos_file_attack", ddos[ddos.target == 1])]:
        # Record group size and share of one-way flows (two statements on one line)
        out[f"{name}_n"] = int(len(d)); out[f"{name}_share_zero_backward"] = float((d[BWD] == 0).mean())
        # Add to the CSV rows
        rows.append((name, len(d), float((d[BWD] == 0).mean())))

    # 2. recall split
    # Attack flows in the Friday DDoS file
    att = ddos[ddos.target == 1]
    # Boolean mask: attack flows with zero backward packets (one-way)
    ow = att[BWD] == 0
    # Record number of attack flows and overall recall (the mean of True/False predictions) (two statements on one line)
    out["ddos_attack_flows"] = int(len(att)); out["recall_all"] = float(att.pred.mean())
    # Record count and recall for one-way attack flows (two statements on one line)
    out["n_one_way_attack"] = int(ow.sum()); out["recall_one_way_attack"] = float(att.pred[ow].mean())
    # Record count and recall for attack flows that did have replies (two statements on one line)
    out["n_with_replies_attack"] = int((~ow).sum()); out["recall_with_replies_attack"] = float(att.pred[~ow].mean())

    # 3. false alarms on Friday benign
    # Benign flows in the Friday DDoS file
    ben = ddos[ddos.target == 0]
    # Mask for benign flows that are one-way
    bow = ben[BWD] == 0
    # False alarm rate on all benign flows (share predicted as attack)
    out["friday_benign_false_alarm_rate_all"] = float(ben.pred.mean())
    # Number of one-way benign flows
    out["friday_benign_one_way_n"] = int(bow.sum())
    # False alarm rate for one-way benign flows; None if there are none
    out["friday_benign_false_alarm_rate_one_way"] = float(ben.pred[bow].mean()) if bow.any() else None
    # False alarm rate for benign flows with replies
    out["friday_benign_false_alarm_rate_with_replies"] = float(ben.pred[~bow].mean())

    # Make sure the output folder exists
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    # Save the full results dictionary as JSON
    (config.EVALUATION_DIR / "one_way_flow_check.json").write_text(json.dumps(out, indent=2))
    # Save the group shares as a CSV table
    pd.DataFrame(rows, columns=["group", "n_flows", "share_zero_backward_packets"]).to_csv(
        config.EVALUATION_DIR / "one_way_flow_check.csv", index=False)
    # Print the results
    print(json.dumps(out, indent=2))


# Run only when executed directly
if __name__ == "__main__":
    # Start the check
    main()
