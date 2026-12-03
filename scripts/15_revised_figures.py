"""Revised thesis figures (reads SAVED results only; no model is trained; runs in seconds).

Only recall_by_bin() is run now (the other two figures are superseded by Figs 4.1-4.4). It writes the figure under the ORIGINAL file names (it replaces the older versions made by
scripts 05, 13 and 14, so run this script AFTER those scripts, never before):
  outputs/figures/performance_by_k.png        one dot per forest seed instead of mean +/- SD bands
  outputs/figures/ddos_recall_by_bin.png      zero-recall bars labelled; marked exploratory
  outputs/figures/feature_selection_stability.png   adds spread (SD over 190 pairs)

Why: per-seed Friday recall is two-clustered (about 63% or much lower), so a mean +/- SD band
suggests values that no seed produced. Run from the scripts folder:  %run "../scripts/15_revised_figures.py"
"""
# json reads the saved stability summary
import json
# numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# matplotlib imported first so the backend can be chosen
import matplotlib
# Non-interactive "Agg" backend: figures are saved to file
matplotlib.use("Agg")
# pyplot plotting interface
import matplotlib.pyplot as plt
# Project config (paths)
import config

# Colour constants: teal = Mutual Information, rust = permutation importance, grey = full-feature baseline
TEAL, RUST, GREY = "#20808D", "#A84B2F", "#4D4D4D"
# Subset sizes k shown on the x-axis of the performance figure
K_VALUES = [5, 10, 15, 20, 30, 40, 50]
# Apply the clean white-grid style to every figure in this script
plt.style.use("seaborn-v0_8-whitegrid")


# Figure of performance versus k with one dot per Random Forest seed (superseded, no longer run)
def performance_by_k():
    # Load all saved model runs (no training happens here)
    runs = pd.read_csv(config.EVALUATION_DIR / "performance_by_k_runs.csv")
    # Convert recall from a fraction to percent
    runs["recall"] *= 100
    # Convert balanced accuracy to percent
    runs["balanced_accuracy"] *= 100
    # Two panels: (dataset, metric column, title); Wednesday uses balanced accuracy, Friday DDoS uses recall
    panels = [("wednesday_outer_test", "balanced_accuracy",
               "Wednesday outer test: balanced accuracy (%)\n(y-axis starts at 98)"),
              ("friday_ddos", "recall", "Friday DDoS: attack recall (%)\n(one dot per Random Forest seed)")]
    # Create the two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    # Map each k (and 66 for all features) to an evenly spaced x position 0, 1, 2, ...
    xpos = {k: i for i, k in enumerate(K_VALUES + [66])}
    # Small horizontal offsets so the two methods' dots do not overlap at the same k
    off = {"Mutual Information": -0.15, "Permutation importance": 0.15, "Full-feature baseline (66)": 0.0}
    # Colour for each condition
    col = {"Mutual Information": TEAL, "Permutation importance": RUST, "Full-feature baseline (66)": GREY}
    # Loop over the two panels
    for ax, (ds, metric, title) in zip(axes, panels):
        # Runs for this panel's dataset
        d = runs[runs.dataset == ds]
        # Loop over the two selection methods
        for name in ["Mutual Information", "Permutation importance"]:
            # Runs for this method
            g = d[d.method == name]
            # Mean metric per k over the seeds, in k order
            means = g.groupby("k")[metric].mean().reindex(K_VALUES)
            # Thin line joining the seed means across k
            ax.plot([xpos[k] + off[name] for k in K_VALUES], means.values, color=col[name], lw=1.4, alpha=0.7, zorder=2)
            # Loop over k to draw the individual seed dots
            for k in K_VALUES:
                # Metric values of every seed at this k
                v = g[g.k == k][metric].to_numpy()
                # Scatter one dot per seed, jittered slightly sideways so they are visible; the label is set only once (first k) so the legend has one entry per method
                ax.scatter(np.full(len(v), xpos[k] + off[name]) + np.linspace(-0.04, 0.04, len(v)), v,
                           s=26, color=col[name], edgecolor="white", linewidth=0.5, zorder=3,
                           label=name if k == K_VALUES[0] else None)
        # Rows for the full 66-feature baseline
        g = d[d.k == 66]
        # Its per-seed metric values
        v = g[metric].to_numpy()
        # Scatter the baseline seeds at x position of 66 (jittered)
        ax.scatter(np.full(len(v), xpos[66]) + np.linspace(-0.06, 0.06, len(v)), v, s=26, color=GREY,
                   edgecolor="white", linewidth=0.5, zorder=3, label="Full-feature baseline (66)")
        # Short horizontal line at the baseline mean
        ax.hlines(v.mean(), xpos[66] - 0.3, xpos[66] + 0.3, color=GREY, lw=2)
        # Dashed line across the panel at the baseline mean for reference
        ax.axhline(v.mean(), color=GREY, ls="--", lw=1, alpha=0.6)
        # Put x-ticks at the evenly spaced positions
        ax.set_xticks(list(xpos.values()))
        # Label the ticks with k values and "66 (all)"
        ax.set_xticklabels([str(k) for k in K_VALUES] + ["66\n(all)"])
        # X-axis label
        ax.set_xlabel("Number of selected features k")
        # Panel title
        ax.set_title(title, fontsize=10.5)
        # Hide top and right borders
        ax.spines[["top", "right"]].set_visible(False)
    # Wednesday panel: y-axis starts at 98 because balanced accuracy is very close to 100
    axes[0].set_ylim(98.0, 100.05)
    # Friday panel: recall axis from -3 to 103 so dots at 0 and 100 are visible
    axes[1].set_ylim(-3, 103)
    # Legend on the left panel
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    # Overall figure title
    fig.suptitle("Performance versus number of selected features (lines join the seed means; dashed line = full-feature mean)", fontsize=11)
    # Adjust spacing
    fig.tight_layout()
    # Save under the original file name, replacing the older version
    fig.savefig(config.FIGURES_DIR / "performance_by_k.png", dpi=200)
    # Close the figure to free memory
    plt.close(fig)


# Bar chart of Friday DDoS recall per decile of three features
def recall_by_bin():
    # Load the saved decile table produced by script 14
    bins = pd.read_csv(config.EVALUATION_DIR / "ddos_diagnosis_recall_by_decile.csv")
    # The distinct features in that table (one panel each)
    feats = list(bins.feature.unique())
    # One panel per feature, sharing the y-axis
    fig, axes = plt.subplots(1, len(feats), figsize=(12.5, 4.2), sharey=True)
    # Loop over the panels and features (atleast_1d works even if there is only one axis)
    for ax, f in zip(np.atleast_1d(axes), feats):
        # Rows for this feature
        d = bins[bins.feature == f]
        # Recall as percent
        pct = d.recall.to_numpy() * 100
        # Bar per decile
        ax.bar(d.decile, pct, color=TEAL)
        # Loop over deciles and their recall values to write labels
        for x, v in zip(d.decile, pct):
            # Put a text label above each bar: whole percent if at least 1, "0%" if below 0.05, otherwise one decimal; this makes zero-recall bars visible
            ax.text(x, v + 1.5, f"{v:.0f}%" if v >= 1 else ("0%" if v < 0.05 else f"{v:.1f}%"), ha="center", fontsize=8)
        # Panel title
        ax.set_title(f"by decile of\n{f}", fontsize=10)
        # X-ticks at deciles 1 to 10
        ax.set_xticks(range(1, 11))
        # X-axis label
        ax.set_xlabel("Decile (1 = lowest values)")
        # Y-axis from 0 to 112 leaving room for the labels
        ax.set_ylim(0, 112)
        # Hide top and right borders
        ax.spines[["top", "right"]].set_visible(False)
    # Y-axis label on the first panel
    np.atleast_1d(axes)[0].set_ylabel("DDoS attack recall (%), MI-20, seed 2026")
    # Overall title marking the analysis as post hoc and exploratory
    fig.suptitle("Friday DDoS: recall of the mutual-information model by decile (post hoc, exploratory)", fontsize=11)
    # Adjust spacing
    fig.tight_layout()
    # Save the figure (same file name as script 14, replacing it)
    fig.savefig(config.FIGURES_DIR / "ddos_recall_by_bin.png", dpi=200)
    # Close the figure to free memory
    plt.close(fig)


# Bar chart of Jaccard and Kuncheva stability for each method (superseded, no longer run)
def stability_bars():
    # Load the stability summary
    s = json.loads((config.STABILITY_DIR / "stability_summary.json").read_text())
    # Map each method key to its display name and colour
    names = {"mutual_information": ("Mutual Information", TEAL), "permutation_importance": ("Permutation importance", RUST)}
    # Create a single-panel figure
    fig, ax = plt.subplots(figsize=(7.5, 5))
    # Width of each bar
    width = 0.35
    # Loop over methods; i gives the bar offset
    for i, (key, (label, color)) in enumerate(names.items()):
        # Loop over the two stability measures; j gives the group position
        for j, m in enumerate(["jaccard", "kuncheva"]):
            # Mean and standard deviation of the measure for this method (two statements in one line)
            mean, sd = s[key][f"{m}_mean"], s[key][f"{m}_std"]
            # X position of the bar: group position j shifted left or right by method
            x = j + (i - 0.5) * width
            # Draw the bar; the legend label is attached only to the first group
            ax.bar(x, mean, width, color=color, label=label if j == 0 else None)
            # Draw an error bar of +/- 1 SD
            ax.errorbar(x, mean, yerr=sd, color="black", capsize=4, lw=1.2)
            # Print the mean above the error bar
            ax.text(x, mean + sd + 0.03, f"{mean:.3f}", ha="center", fontsize=9)
    # X-ticks at the two groups
    ax.set_xticks([0, 1])
    # Label the groups
    ax.set_xticklabels(["Mean Jaccard similarity", "Mean Kuncheva index"])
    # Y-axis up to 1.25 to leave room for labels
    ax.set_ylim(0, 1.25)
    # Y-axis label
    ax.set_ylabel("Similarity of the top-20 subsets")
    # Title: top-20 subsets across 20 training splits, error bars = SD over 190 pairs
    ax.set_title("Stability of the top-20 subsets across 20 training splits\n(error bars = 1 SD over 190 pairs of splits)", fontsize=10.5)
    # Legend at the top centre
    ax.legend(loc="upper center", ncol=2, frameon=False)
    # Hide top and right borders
    ax.spines[["top", "right"]].set_visible(False)
    # Adjust spacing
    fig.tight_layout()
    # Save the figure
    fig.savefig(config.FIGURES_DIR / "feature_selection_stability.png", dpi=200)
    # Close the figure
    plt.close(fig)


# Run only when executed directly, not on import
if __name__ == "__main__":
    # performance_by_k() and stability_bars() make the older two-method figures, superseded by script 22 and 25
    # (their functions are kept for traceability, but they are no longer run).
    recall_by_bin()
    # Confirm where the figure was saved
    print("Saved ddos_recall_by_bin.png in", config.FIGURES_DIR)
