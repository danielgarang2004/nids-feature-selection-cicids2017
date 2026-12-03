"""Consensus feature tables for the thesis (experiment 1 and experiment 2), with how often each feature was chosen.

Consensus subset = the k features chosen most often across the 20 selection repeats (ties: lower mean rank, then name).
Experiment 1 (Wednesday)  reads outputs/stability/selection_frequency_by_k.csv and consensus_subsets_by_k.json
Experiment 2 (LOFO)       reads outputs/lofo/<family>/selection_frequency_by_k.csv and consensus_subsets.json
Writes outputs/tables_consensus/
  exp1_consensus_k10.csv/.md, exp1_consensus_k20.csv/.md          rows = position, columns = methods, cell = feature (times chosen of 20)
  exp2_<family>_consensus_k10.csv/.md, ..._k20 ...                  same layout, one per hidden family
  feature_frequency_summary.csv                                     how many of the 4 methods x 5 rounds chose each feature (k = 10)
Usage: %run "../scripts/34_consensus_tables.py"
"""
# json reads the consensus subset files.
import json
# Path builds file paths.
from pathlib import Path
# pandas builds and saves the tables.
import pandas as pd

# Project root: one folder above the scripts folder.
ROOT = Path(__file__).resolve().parents[1]
# Folder where the consensus tables are written.
OUT = ROOT / "outputs" / "tables_consensus"
# Create it if missing.
OUT.mkdir(parents=True, exist_ok=True)
# The five hidden families of experiment 2.
FAMILIES = ["flooding", "portscan", "bot", "patator", "web_attack"]
# Maps the method keys used in the saved files to the method names used in the frequency tables.
KEYS = {"mutual_information": "Mutual Information", "permutation_importance": "Permutation importance",
        "gini_importance": "Gini importance", "rfe_random_forest": "RFE (Random Forest)"}
# Number of selection repeats (inner splits) behind each consensus subset, used in the "(n/20)" labels.
NSPLITS = 20


# Builds one table: the consensus features of each method for a given k, with how often each was chosen.
def build(freq, subsets, k):
    # Dictionary of table columns, one per method.
    cols = {}
    # Loop over the four methods.
    for key, name in KEYS.items():
        # The method's consensus subset of size k, in order.
        feats = subsets[key][str(k)]
        # How many splits chose each feature in the top k for this method (selection_count).
        f = freq[(freq.method == name) & (freq.k == k)].set_index("feature").selection_count
        # Column of "feature (times chosen/20)" labels; a feature not found in the counts shows 0.
        cols[name] = [f"{x} ({int(f.get(x, 0))}/{NSPLITS})" for x in feats]
    # Table with rows numbered 1..k (position) and one column per method.
    return pd.DataFrame(cols, index=range(1, k + 1)).rename_axis("Position")


# Saves a table as CSV and as a Markdown table.
def save(df, stem):
    # Write the CSV file.
    df.to_csv(OUT / f"{stem}.csv")
    # Column names, with Position first.
    cols = ["Position"] + list(df.columns)
    # Markdown header row and separator row.
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    # Loop over the table rows.
    for pos, row in df.iterrows():
        # Add one Markdown line per row.
        lines.append("| " + " | ".join([str(pos)] + [str(v) for v in row]) + " |")
    # Write the Markdown file.
    (OUT / f"{stem}.md").write_text("\n".join(lines) + "\n")


# experiment 1
# Experiment 1: load how often each feature was selected.
freq1 = pd.read_csv(ROOT / "outputs" / "stability" / "selection_frequency_by_k.csv")
# Experiment 1: load the consensus subsets.
sub1 = json.load(open(ROOT / "outputs" / "stability" / "consensus_subsets_by_k.json"))
# Tables for k = 10 and k = 20.
for k in (10, 20):
    # Build and save the table for this k.
    save(build(freq1, sub1, k), f"exp1_consensus_k{k}")

# experiment 2
# Counter of how many times each feature appears in a consensus subset.
count = {}
# Experiment 2: loop over the hidden-family rounds.
for fam in FAMILIES:
    # Folder of this round's results.
    base = ROOT / "outputs" / "lofo" / fam
    # Load how often each feature was selected in this round.
    freq = pd.read_csv(base / "selection_frequency_by_k.csv")
    # Load this round's consensus subsets.
    sub = json.load(open(base / "consensus_subsets.json"))
    # Tables for k = 10 and k = 20.
    for k in (10, 20):
        # Build and save this round's table for this k.
        save(build(freq, sub, k), f"exp2_{fam}_consensus_k{k}")
    # Loop over the four methods.
    for key in KEYS:
        # Loop over the 10 features of this method's k = 10 subset.
        for feat in sub[key]["10"]:
            # Add one to that feature's count.
            count[feat] = count.get(feat, 0) + 1
# Sorted counts as a Series: how many of the methods and rounds chose each feature at k = 10.
s = pd.Series(count).sort_values(ascending=False).rename("times_in_a_consensus_subset_k10")
# Save the counts with the maximum possible (5 rounds x 4 methods = 20).
s.to_frame().assign(max_possible=len(FAMILIES) * len(KEYS)).rename_axis("feature").to_csv(OUT / "feature_frequency_summary.csv")
# Print where the tables were saved.
print("Saved to", OUT)
# Print the Markdown files written.
print(sorted(p.name for p in OUT.iterdir() if p.suffix == ".md"))
# Print the ten most often chosen features.
print(s.head(10))
