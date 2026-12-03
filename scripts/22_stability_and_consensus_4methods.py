"""Stability and consensus subsets for the four selection methods.

Uses ONLY the saved ranking files (no retraining, no access to the data):

  mutual_information      (filter)                       02_run_20_seeds.py
  permutation_importance  (model-based, post hoc)        02_run_20_seeds.py
  gini_importance         (embedded)                     21_gini_rfe_rankings.py
  rfe_random_forest       (wrapper-style elimination)    21_gini_rfe_rankings.py

For every method and every k in K_VALUES:
  * mean pairwise Jaccard and Kuncheva index over the 190 pairs of the 20 splits
    (Kuncheva is the main measure; p = number of candidate features),
  * the consensus subset: features ranked by how many of the 20 splits placed them
    in the top k (descending), then by mean rank (ascending), then by name;
    the first k are the consensus subset.  This is the rule of scripts 03, 13 and 20.
Also reported: the overlap between the consensus subsets of every pair of methods.

The existing outputs of script 12 (stability_by_k.*) are left untouched.

Outputs
  outputs/stability/stability_by_k_4methods.csv
  outputs/stability/selection_frequency_by_k.csv
  outputs/stability/consensus_subsets_by_k.json         (read by scripts 23 and 24)
  outputs/stability/method_overlap_by_k.csv
  outputs/figures/tables/table_stability_by_k_4methods.csv / .md
  outputs/figures/stability_by_k_4methods.png
"""
# json writes the consensus subsets to disk
import json
# combinations enumerates all pairs of seeds (20 seeds give 190 pairs)
from itertools import combinations

# numpy for means and SDs
import numpy as np
# pandas for tables
import pandas as pd
# matplotlib is imported first so the backend can be chosen
import matplotlib
# non-interactive backend: figures are only saved to files
matplotlib.use("Agg")
# pyplot for drawing the stability figure
import matplotlib.pyplot as plt

# project paths and constants
import config

# subset sizes evaluated in the thesis
K_VALUES = [5, 10, 15, 20, 30, 40, 50]
# display name -> ranking file key for the four selection methods
METHODS = {
    "Mutual Information": "mutual_information",
    "Permutation importance": "permutation_importance",
    "Gini importance": "gini_importance",
    "RFE (Random Forest)": "rfe_random_forest",
}
# fixed colour per method so figures are consistent
COLORS = {
    "Mutual Information": "#20808D",
    "Permutation importance": "#A84B2F",
    "Gini importance": "#6B4E9B",
    "RFE (Random Forest)": "#C28A00",
}


# converts a DataFrame to a Markdown table string (no extra library needed)
def md_table(df):
    # column headers as text
    cols = [str(c) for c in df.columns]
    # header row plus the separator row of the Markdown table
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    # go through the data rows
    for _, r in df.iterrows():
        # add one Markdown row per data row; None is shown as empty
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r.tolist()) + " |")
    # join all lines into one string and return it
    return "\n".join(lines)


# loads the saved ranking of one method for every seed
def load_rankings(method_key):
    """Return {seed: DataFrame(feature, rank)} for the 20 splits."""
    # dictionary seed -> ranking table
    out = {}
    # loop over the 20 selection seeds
    for seed in config.SEEDS:
        # path of this seed's ranking file for this method
        path = config.RANKINGS_DIR / f"seed_{seed}_{method_key}.csv"
        # check the file exists
        if not path.exists():
            # stop with a message telling which scripts to run first
            raise FileNotFoundError(f"Missing {path}. Run 02_run_20_seeds.py and 21_gini_rfe_rankings.py first.")
        # keep only the feature name and its rank
        out[seed] = pd.read_csv(path)[["feature", "rank"]]
    # return all rankings
    return out


# Jaccard similarity of two feature sets: shared features / all distinct features (0 to 1)
def jaccard(a, b):
    # size of intersection divided by size of union
    return len(a & b) / len(a | b)


# Kuncheva index of two size-k subsets from p candidate features; corrects overlap for chance
def kuncheva(a, b, k, p):
    # r = number of features the two subsets share
    r = len(a & b)
    # (r*p - k^2) / (k*(p-k)): 1 = identical, about 0 = no better than chance overlap
    return (r * p - k * k) / (k * (p - k))


# builds the per-feature selection counts and the consensus order for one k
def consensus_table(rankings, k):
    """Selection count (top k), mean rank and the consensus order, as in script 13."""
    # stack all seeds' rankings into one long table, tagging each with its seed
    allr = pd.concat([r.assign(seed=s) for s, r in rankings.items()], ignore_index=True)
    # per feature: selection_count = number of seeds with rank <= k; average_rank = mean rank over seeds
    summ = (allr.groupby("feature")
            .agg(selection_count=("rank", lambda v: int((v <= k).sum())), average_rank=("rank", "mean"))
            .reset_index())
    # sort by selection count (high first), then average rank (low first), then name for ties, and renumber rows
    return summ.sort_values(["selection_count", "average_rank", "feature"],
                            ascending=[False, True, True]).reset_index(drop=True)


# runs the stability and consensus analysis
def main():
    # accumulators: stability rows, selection-frequency tables, consensus subsets
    stability_rows, freq_rows, consensus = [], [], {}
    # loop over the four methods
    for name, key in METHODS.items():
        # load this method's 20 rankings
        rankings = load_rankings(key)
        # p = number of candidate features (distinct features in the first seed's ranking)
        p = rankings[config.SEEDS[0]]["feature"].nunique()
        # dictionary of consensus subsets for this method, keyed by k
        consensus[key] = {}
        # loop over subset sizes
        for k in K_VALUES:
            # for each seed, the set of the top-k features by rank
            sets = {s: set(r.sort_values("rank").head(k)["feature"]) for s, r in rankings.items()}
            # Jaccard similarity for every pair of seeds
            J = [jaccard(sets[a], sets[b]) for a, b in combinations(config.SEEDS, 2)]
            # Kuncheva index for every pair of seeds (main stability measure)
            K = [kuncheva(sets[a], sets[b], k, p) for a, b in combinations(config.SEEDS, 2)]
            # store one summary row: mean, SD (ddof=1) and minimum of both measures over the pairs, plus the overlap expected by chance (k*k/p)
            stability_rows.append(dict(
                Method=name, k=k, Pairs=len(J), Features_p=p,
                Mean_Jaccard=np.mean(J), SD_Jaccard=np.std(J, ddof=1), Min_Jaccard=np.min(J),
                Mean_Kuncheva=np.mean(K), SD_Kuncheva=np.std(K, ddof=1), Min_Kuncheva=np.min(K),
                Chance_overlap=k * k / p))
            # selection counts and consensus order for this method and k
            table = consensus_table(rankings, k)
            # the consensus subset = first k features of that order, saved under k as text
            consensus[key][str(k)] = table.head(k)["feature"].tolist()
            # consensus rows with method, k and an in-consensus flag attached
            top = table.head(k).assign(method=name, k=k, in_consensus=True)
            # keep for the selection-frequency file
            freq_rows.append(top)

    # stability summary table
    res = pd.DataFrame(stability_rows)
    # make sure the stability output folder exists
    config.STABILITY_DIR.mkdir(parents=True, exist_ok=True)
    # make sure the figure tables folder exists
    (config.FIGURES_DIR / "tables").mkdir(parents=True, exist_ok=True)
    # save the full-precision stability table
    res.to_csv(config.STABILITY_DIR / "stability_by_k_4methods.csv", index=False)
    # round to 3 decimals for the thesis table
    rounded = res.round(3)
    # save the rounded table as CSV
    rounded.to_csv(config.FIGURES_DIR / "tables" / "table_stability_by_k_4methods.csv", index=False)
    # save the rounded table as a Markdown file
    (config.FIGURES_DIR / "tables" / "table_stability_by_k_4methods.md").write_text(md_table(rounded), encoding="utf-8")
    # combine all consensus rows, keep the five key columns and save them as the selection-frequency file
    pd.concat(freq_rows, ignore_index=True)[
        ["method", "k", "feature", "selection_count", "average_rank"]
    ].to_csv(config.STABILITY_DIR / "selection_frequency_by_k.csv", index=False)
    # save the consensus subsets as JSON (read by scripts 23 and 24)
    (config.STABILITY_DIR / "consensus_subsets_by_k.json").write_text(json.dumps(consensus, indent=1))

    # Overlap between the consensus subsets of different methods.
    # list of method-pair overlap results
    overlap = []
    # list of (display name, key) pairs
    keys = list(METHODS.items())
    # loop over subset sizes
    for k in K_VALUES:
        # loop over every pair of different methods
        for (n1, k1), (n2, k2) in combinations(keys, 2):
            # consensus subsets of the two methods at this k, as sets
            a, b = set(consensus[k1][str(k)]), set(consensus[k2][str(k)])
            # record how many features the two consensus subsets share and their Jaccard overlap
            overlap.append(dict(k=k, method_a=n1, method_b=n2, shared=len(a & b),
                                jaccard=round(jaccard(a, b), 3)))
    # save the method-overlap table
    pd.DataFrame(overlap).to_csv(config.STABILITY_DIR / "method_overlap_by_k.csv", index=False)

    # clean grid style for the figure
    plt.style.use("seaborn-v0_8-whitegrid")
    # two panels side by side (Jaccard and Kuncheva) sharing the x axis
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    # one panel per measure; each entry gives the mean column, SD column and panel title
    for ax, (col, sd, title) in zip(axes, [("Mean_Jaccard", "SD_Jaccard", "Mean pairwise Jaccard"),
                                           ("Mean_Kuncheva", "SD_Kuncheva", "Mean pairwise Kuncheva index")]):
        # one line per method in each panel
        for name in METHODS:
            # rows of the results table for this method
            d = res[res.Method == name]
            # plot the mean against k
            ax.plot(d.k, d[col], marker="o", lw=2, color=COLORS[name], label=name)
            # shaded band of mean +/- 1 SD, with the upper edge capped at 1.0
            ax.fill_between(d.k, d[col] - d[sd], np.minimum(d[col] + d[sd], 1.0), color=COLORS[name], alpha=0.12)
        # panel title, x label and ticks at the tested k values
        ax.set_title(title); ax.set_xlabel("Subset size k"); ax.set_xticks(K_VALUES)
        # y range slightly wider than 0-1; hide top and right frame lines
        ax.set_ylim(-0.05, 1.05); ax.spines[["top", "right"]].set_visible(False)
    # y label on the left panel
    axes[0].set_ylabel("Similarity across 20 training splits")
    # legend in the left panel only
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    # overall figure title
    fig.suptitle("Selection stability of four methods (band = ±1 SD over 190 pairs)")
    # tidy the layout
    fig.tight_layout()
    # save the figure as a 200 dpi PNG
    fig.savefig(config.FIGURES_DIR / "stability_by_k_4methods.png", dpi=200)

    # print the key stability numbers
    print(rounded[["Method", "k", "Mean_Jaccard", "Mean_Kuncheva", "SD_Kuncheva", "Min_Kuncheva"]].to_string(index=False))
    # heading for the overlap printout
    print("\nOverlap of consensus subsets (shared features) for k = 10 and 20:")
    # overlap table again as a DataFrame
    ov = pd.DataFrame(overlap)
    # print overlap only for k = 10 and k = 20
    print(ov[ov.k.isin([10, 20])].to_string(index=False))


# run main() only when executed as a script
if __name__ == "__main__":
    # start the analysis
    main()
