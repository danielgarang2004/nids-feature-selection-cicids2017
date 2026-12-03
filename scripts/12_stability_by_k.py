"""Stability of the selected subset for several subset sizes k.

Uses ONLY the 40 saved ranking files (no retraining, no data access).
For each method and each k, take the top-k features of each of the 20 seeds,
compute pairwise Jaccard and Kuncheva (p = number of features) over the
190 pairs, and summarise.  Writes:
  outputs/stability/stability_by_k.csv
  outputs/figures/tables/table_stability_by_k.csv / .md
  outputs/figures/stability_by_k.png
"""
# combinations generates every unordered pair of seeds (20 seeds give 190 pairs)
from itertools import combinations
# numpy for means and standard deviations, pandas for tables
import numpy as np, pandas as pd
# matplotlib is imported first so the backend can be set before pyplot
import matplotlib
# Use the non-interactive "Agg" backend so figures are written to file without a display
matplotlib.use("Agg")
# pyplot is the plotting interface
import matplotlib.pyplot as plt
# Paths to the saved rankings, stability and figure folders, and the 20 training seeds (42-61)
from config import RANKINGS_DIR, STABILITY_DIR, FIGURES_DIR, SEEDS


# Small helper to write a DataFrame as a markdown table
def md_table(df):
    """Minimal markdown table writer (avoids the optional 'tabulate' dependency)."""
    # Column names as strings for the header row
    cols = [str(c) for c in df.columns]
    # Build the header line and the separator line of the markdown table
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    # Loop over the table rows (the row index is not needed, hence _)
    for _, r in df.iterrows():
        # Add one markdown row; missing values (None) become empty text, everything else is converted to string
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r.tolist()) + " |")
    # Join all lines with newlines to give the final markdown text
    return "\n".join(lines)

# Subset sizes k to evaluate (the main analysis uses k=20)
KS = [5, 10, 15, 20, 30, 40, 50]
# Maps the display name of each method to the file-name key used in the ranking files
METHODS = {"Mutual Information": "mutual_information", "Permutation importance": "permutation_importance"}
# Colour of each method in the plot
COLORS = {"Mutual Information": "#20808D", "Permutation importance": "#A84B2F"}


# Helper that loads the 20 per-seed rankings of one method
def load(method_key):
    # out will hold seed -> ordered feature list; features is set on the first seed
    out, features = {}, None
    # Loop over each of the 20 seeds
    for s in SEEDS:
        # Read this seed's ranking file and sort by rank so the best feature comes first
        df = pd.read_csv(RANKINGS_DIR / f"seed_{s}_{method_key}.csv").sort_values("rank")
        # Store the ordered feature names for this seed
        out[s] = list(df["feature"])
        # Remember the full feature set from the first seed (p = number of candidate features); later seeds do not change it
        features = set(df["feature"]) if features is None else features
    # Return the rankings and p, the total number of features
    return out, len(features)


# Jaccard similarity of two subsets
def jaccard(a, b):
    # Size of the intersection divided by size of the union (1 = identical, 0 = disjoint)
    return len(a & b) / len(a | b)


# Kuncheva index: stability corrected for the overlap expected by chance, for subsets of equal size k out of p features
def kuncheva(a, b, k, p):
    # r is the number of features the two subsets share
    r = len(a & b)
    # Kuncheva formula (r*p - k^2) / (k*(p-k)); 1 = identical, about 0 = chance-level overlap, negative = below chance
    return (r * p - k * k) / (k * (p - k))


# Will collect one summary row per method and k
rows = []
# Loop over the two methods
for name, key in METHODS.items():
    # Load the 20 rankings and number of features p for this method
    ranks, p = load(key)
    # Loop over each subset size k
    for k in KS:
        # For each seed, the set of its top-k ranked features
        sets = {s: set(ranks[s][:k]) for s in SEEDS}
        # Jaccard similarity for every pair of seeds (190 values)
        J = [jaccard(sets[a], sets[b]) for a, b in combinations(SEEDS, 2)]
        # Kuncheva index for every pair of seeds, using this k and p
        K = [kuncheva(sets[a], sets[b], k, p) for a, b in combinations(SEEDS, 2)]
        # Summarise this method and k into one record
        rows.append(dict(Method=name, k=k, Pairs=len(J), Features_p=p,
                         # Mean, sample SD (ddof=1) and minimum of the Jaccard values
                         Mean_Jaccard=np.mean(J), SD_Jaccard=np.std(J, ddof=1), Min_Jaccard=np.min(J),
                         # Mean, sample SD and minimum of the Kuncheva values
                         Mean_Kuncheva=np.mean(K), SD_Kuncheva=np.std(K, ddof=1), Min_Kuncheva=np.min(K),
                         # Expected chance overlap k^2/p (how many features two random subsets of size k would share on average)
                         Chance_overlap=k * k / p))
# Convert the records to a DataFrame
res = pd.DataFrame(rows)
# Create the stability output folder if missing
STABILITY_DIR.mkdir(parents=True, exist_ok=True)
# Create the tables folder if missing
(FIGURES_DIR / "tables").mkdir(parents=True, exist_ok=True)
# Save the full-precision results
res.to_csv(STABILITY_DIR / "stability_by_k.csv", index=False)
# Round to 3 decimals for the thesis table
t = res.round(3)
# Save the rounded table as CSV
t.to_csv(FIGURES_DIR / "tables" / "table_stability_by_k.csv", index=False)
# Save the rounded table as markdown using the helper
(FIGURES_DIR / "tables" / "table_stability_by_k.md").write_text(md_table(t), encoding="utf-8")

# Clean white-grid plotting style
plt.style.use("seaborn-v0_8-whitegrid")
# Two side-by-side panels (Jaccard and Kuncheva) sharing the x-axis
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
# Loop over the two panels: which column to plot, its SD column and the panel title
for ax, (col, sd, title) in zip(axes, [("Mean_Jaccard", "SD_Jaccard", "Mean pairwise Jaccard"),
                                       ("Mean_Kuncheva", "SD_Kuncheva", "Mean pairwise Kuncheva index")]):
    # Draw one line per method in each panel
    for name in METHODS:
        # Select the rows for this method
        d = res[res.Method == name]
        # Plot mean similarity against k with circle markers in the method's colour
        ax.plot(d.k, d[col], marker="o", lw=2, color=COLORS[name], label=name)
        # Shade a band of mean +/- 1 SD; the upper edge is capped at 1.0 because the indices cannot exceed 1
        ax.fill_between(d.k, d[col] - d[sd], np.minimum(d[col] + d[sd], 1.0), color=COLORS[name], alpha=0.15)
    # Set title, x-label, x-ticks at the tested k values and y-limits slightly beyond 0-1 (three statements on one line)
    ax.set_title(title); ax.set_xlabel("Subset size k"); ax.set_xticks(KS); ax.set_ylim(-0.05, 1.05)
    # Hide the top and right plot borders for a cleaner look
    ax.spines[["top", "right"]].set_visible(False)
# Label the y-axis on the left panel only
axes[0].set_ylabel("Similarity across 20 training splits")
# Legend in the lower right, without a frame
axes[0].legend(loc="lower right", frameon=False)
# Overall figure title; the band is +/- 1 SD over the 190 seed pairs
fig.suptitle("Selection stability for different subset sizes (band = ±1 SD over 190 pairs)")
# Adjust spacing so labels do not overlap
fig.tight_layout()
# Save the figure at 200 dpi
fig.savefig(FIGURES_DIR / "stability_by_k.png", dpi=200)
# Print the main columns of the rounded table
print(t[["Method", "k", "Mean_Jaccard", "SD_Jaccard", "Mean_Kuncheva", "Min_Kuncheva"]].to_string(index=False))
