"""LOFO step 4: thesis figures and compact tables from the saved tables (no retraining, takes seconds).

Reads  outputs/lofo/analysis/{lofo_summary.csv, lofo_stability_summary.csv, lofo_reading_rule.csv,
                              web_attack_ablation_summary.csv}
Writes outputs/lofo/figures/
  fig1_recall_vs_k.png          hidden-family recall against k, one panel per family and classifier (mean +/- seed SD)
  fig2_recall_vs_fpr.png        hidden-family recall against false-alarm rate (k = 10 and 20)
  fig3_stability_vs_k.png       within-round stability (Kuncheva) against k, mean over the five rounds
  figA1_web_attack_ablation.png appendix: web_attack recall with and without Fwd IAT Min (exploratory)
  table_main_k10_k20.csv/.md    hidden recall, FPR, balanced accuracy at k = 10 and 20, with the full-feature baseline
  table_reading_rule_counts.csv how often each reading-rule label occurs
Usage: python scripts/33_lofo_figures.py     (or %run in the notebook)
"""
# Path builds file paths.
from pathlib import Path
# numpy for positions and conditional text.
import numpy as np
# pandas reads the saved tables.
import pandas as pd
# matplotlib is the plotting library.
import matplotlib
# Use the file-only Agg backend so figures save without a screen.
matplotlib.use("Agg")
# pyplot is the plotting interface.
import matplotlib.pyplot as plt

# Project root: one folder above the scripts folder.
ROOT = Path(__file__).resolve().parents[1]
# Folder with the analysis tables written by scripts 31 and 32.
AN = ROOT / "outputs" / "lofo" / "analysis"
# Folder where the thesis figures and tables are written.
OUT = ROOT / "outputs" / "lofo" / "figures"
# Create the figures folder if missing.
OUT.mkdir(parents=True, exist_ok=True)

# The five hidden families, in the same order as the main scripts.
FAMILIES = ["flooding", "portscan", "bot", "patator", "web_attack"]
# The two classifiers.
CLASSIFIERS = ["Random Forest", "XGBoost"]
# The four selection methods, named as in the saved tables.
METHODS = ["Mutual Information", "Permutation importance", "Gini importance", "RFE (Random Forest)"]
# colour-blind-safe colours plus different line styles and markers, so the figures also read in grey-scale
# Per method: colour, line style and marker (fixed so every figure uses the same look for the same method).
STYLE = {
    "Mutual Information": ("#0072B2", "-", "o"),
    "Permutation importance": ("#D55E00", "-", "s"),
    "Gini importance": ("#009E73", "--", "^"),
    "RFE (Random Forest)": ("#CC79A7", "--", "D"),
}
# Grey used for random subsets and guide lines.
GREY = "#6b6b6b"
# Global plot defaults: font size 9, no top or right axis lines, figure resolution 110 dpi.
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})

# Load the summary table (means and SDs over model seeds, in percent).
s = pd.read_csv(AN / "lofo_summary.csv")
# Keep only evaluations on the hidden family.
hid = s[s.eval_set == "hidden"]

# ---------------------------------------------------------------- Figure 1
# Figure 1: a grid of panels, one row per classifier and one column per family, with shared axes.
fig, axes = plt.subplots(2, 5, figsize=(16, 6.2), sharex=True, sharey=True)
# Loop over classifiers (rows).
for r, clf in enumerate(CLASSIFIERS):
    # Loop over families (columns).
    for c, fam in enumerate(FAMILIES):
        # The panel for this classifier and family.
        ax = axes[r, c]
        # Hidden-family results for this family and classifier.
        d = hid[(hid.hidden_family == fam) & (hid.classifier == clf)]
        # Loop over the four methods.
        for m in METHODS:
            # This method's results ordered by k.
            x = d[d.method == m].sort_values("k")
            # Colour, line style and marker for the method.
            col, ls, mk = STYLE[m]
            # Plot mean recall against k.
            ax.plot(x.k, x.recall_mean, color=col, ls=ls, marker=mk, ms=4, lw=1.4, label=m)
            # Shade mean plus or minus one SD, clipped to the 0 to 100 percent range.
            ax.fill_between(x.k, (x.recall_mean - x.recall_sd).clip(lower=0), (x.recall_mean + x.recall_sd).clip(upper=100),
                            color=col, alpha=0.12, lw=0)
        # Random-subset results ordered by k.
        rs = d[d.method == "Random subset"].sort_values("k")
        # Plot the mean recall of random subsets as a grey dotted line.
        ax.plot(rs.k, rs.recall_mean, color=GREY, ls=":", marker=".", lw=1.2, label="Random subsets (mean)")
        # Recall of the full-feature baseline in this panel.
        full = d[d.method == "Full-feature baseline"].recall_mean
        # If the baseline exists...
        if len(full):
            # ...draw it as a horizontal line (the text says 66 features).
            ax.axhline(float(full.iloc[0]), color="black", lw=0.9, ls="-.", label="All 66 features")
        # Set a panel title (this is overwritten by the title set below).
        ax.set_title(f"{fam}" + (f"\n{clf}" if c == 0 else ""), fontsize=9, loc="left")
        # Only the bottom row gets an x label.
        if r == 1:
            # Label the x axis.
            ax.set_xlabel("k (features kept)")
        # Only the first column gets a y label.
        if c == 0:
            # Label the y axis.
            ax.set_ylabel("Hidden-family recall (%)")
        # Y limits just beyond 0 to 100 so points at the edges stay visible.
        ax.set_ylim(-3, 103)
        # Mark the k values on the x axis.
        ax.set_xticks([5, 10, 20, 30, 50])
        # Final panel title: classifier and family.
        ax.set_title(f"{clf} - {fam}", fontsize=9, loc="left")
# Collect legend entries from the first panel.
h, l = axes[0, 0].get_legend_handles_labels()
# Add one shared legend at the bottom.
fig.legend(h, l, loc="lower center", ncol=6, frameon=False)
# Overall figure title.
fig.suptitle("Recall on the attack family that was never seen in training (mean over 5 model seeds, band = 1 SD)", y=0.99)
# Fit the layout, leaving room for the legend and title.
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
# Save figure 1.
fig.savefig(OUT / "fig1_recall_vs_k.png", dpi=200)
# Close the figure to free memory.
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# Figure 2: one panel per family, sharing the y axis.
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharey=True)
# Loop over families.
for c, fam in enumerate(FAMILIES):
    # The panel for this family.
    ax = axes[c]
    # Loop over classifiers with a line style for each.
    for clf, edge in zip(CLASSIFIERS, ["-", "--"]):
        # Hidden-family results for this family and classifier at k = 10 and 20.
        d = hid[(hid.hidden_family == fam) & (hid.classifier == clf) & (hid.k.isin([10, 20]))]
        # Loop over methods.
        for m in METHODS:
            # Loop over this method's rows (one per k).
            for _, row in d[d.method == m].iterrows():
                # Colour, line style and marker for the method.
                col, ls, mk = STYLE[m]
                # Filled markers are Random Forest; open markers are XGBoost.
                filled = clf == "Random Forest"
                # Plot a point: false-alarm rate (at least 0.01 so it can sit on the log axis) against recall, filled or open by classifier.
                ax.scatter(max(row.fpr_mean, 0.01), row.recall_mean, color=col if filled else "white", edgecolor=col,
                           marker=mk, s=34 if row.k == 20 else 20, linewidths=1.1, zorder=3)
        # Full-feature baseline row for this family and classifier.
        f = hid[(hid.hidden_family == fam) & (hid.classifier == clf) & (hid.method == "Full-feature baseline")]
        # If the baseline exists...
        if len(f):
            # Plot the full-feature baseline as a star, with the same 0.01 minimum.
            ax.scatter(max(float(f.fpr_mean.iloc[0]), 0.01), float(f.recall_mean.iloc[0]), color="black",
                       marker="*", s=70 if clf == "Random Forest" else 55,
                       facecolors="black" if clf == "Random Forest" else "white", edgecolors="black", zorder=4)
    # Log scale for the false-alarm axis.
    ax.set_xscale("log")
    # Panel title is the family.
    ax.set_title(fam, fontsize=9, loc="left")
    # Label the x axis.
    ax.set_xlabel("False-alarm rate (%) (log scale)")
    # Y limits just beyond 0 to 100.
    ax.set_ylim(-3, 103)
    # Only the first panel gets a y label.
    if c == 0:
        # Label the y axis.
        ax.set_ylabel("Hidden-family recall (%)")
    # Dotted vertical line at 1% false-alarm rate as a guide.
    ax.axvline(1, color=GREY, lw=0.6, ls=":")
# Line2D is needed to build the legend entries by hand.
from matplotlib.lines import Line2D
# One legend entry per method.
hand = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][2], ls="", label=m) for m in METHODS]
# Add entries for the baseline star and for the marker conventions (filled/open, large/small).
hand += [Line2D([], [], color="black", marker="*", ls="", label="All 66 features"),
         Line2D([], [], color=GREY, marker="o", ls="", label="filled = Random Forest"),
         Line2D([], [], color=GREY, marker="o", mfc="white", ls="", label="open = XGBoost"),
         Line2D([], [], color=GREY, marker="o", ms=7, ls="", label="large = k 20, small = k 10")]
# One shared legend at the bottom.
fig.legend(handles=hand, loc="lower center", ncol=8, frameon=False, fontsize=8)
# Overall title explaining how to read the plot.
fig.suptitle("Detection against false alarms: top-left is better. High recall bought with more false alarms sits to the right", y=0.99)
# Fit the layout, leaving room for the legend.
fig.tight_layout(rect=(0, 0.13, 1, 0.95))
# Save figure 2.
fig.savefig(OUT / "fig2_recall_vs_fpr.png", dpi=200)
# Close the figure.
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
# Load the stability summary (Kuncheva by round, method and k).
st = pd.read_csv(AN / "lofo_stability_summary.csv")
# Per method and k: mean, lowest and highest of the per-round Kuncheva values.
g = st.groupby(["Method", "k"]).agg(mean=("Mean_Kuncheva", "mean"), lo=("Mean_Kuncheva", "min"), hi=("Mean_Kuncheva", "max")).reset_index()
# Figure 3: a single panel.
fig, ax = plt.subplots(figsize=(6.4, 4))
# Loop over methods.
for m in METHODS:
    # This method's values ordered by k.
    x = g[g.Method == m].sort_values("k")
    # Colour, line style and marker for the method.
    col, ls, mk = STYLE[m]
    # Plot the mean stability line.
    ax.plot(x.k, x["mean"], color=col, ls=ls, marker=mk, ms=4, label=m)
    # Shade from the lowest to the highest round.
    ax.fill_between(x.k, x.lo, x.hi, color=col, alpha=0.12, lw=0)
# Label the x axis.
ax.set_xlabel("k (features kept)")
# Label the y axis.
ax.set_ylabel("Kuncheva stability index")
# Y limits for an index that is at most 1.
ax.set_ylim(0, 1.03)
# Mark the k values on the x axis.
ax.set_xticks([5, 10, 15, 20, 30, 40, 50])
# Title stating what the line and band are.
ax.set_title("Stability of the selected subset across 20 inner splits\n(line = mean of the five rounds, band = lowest to highest round)", fontsize=9, loc="left")
# Add the legend.
ax.legend(frameon=False, fontsize=8)
# Fit the layout.
fig.tight_layout()
# Save figure 3.
fig.savefig(OUT / "fig3_stability_vs_k.png", dpi=200)
# Close the figure.
plt.close(fig)

# ---------------------------------------------------------------- Appendix figure (exploratory ablation)
# File with the exploratory web_attack ablation results from script 32.
ab_file = AN / "web_attack_ablation_summary.csv"
# Draw the appendix figure only if that file exists.
if ab_file.exists():
    # Load the ablation summary.
    ab = pd.read_csv(ab_file)
    # The six variants to show, in order.
    keep = ["PI-10", "PI-10 minus Fwd IAT Min", "PI-20", "PI-20 minus Fwd IAT Min", "Full", "Full minus Fwd IAT Min"]
    # One panel for the appendix figure.
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    # Bar width.
    w = 0.38
    # Loop over classifiers (one bar per variant for each).
    for i, clf in enumerate(CLASSIFIERS):
        # This classifier's rows, picked and ordered by variant.
        v = ab[ab.classifier == clf].set_index("variant").loc[keep]
        # Bar positions, offset so the two classifiers sit side by side.
        pos = np.arange(len(keep)) + (i - 0.5) * w
        # Draw recall bars with SD error bars; Random Forest is solid blue, XGBoost is open with hatching.
        ax.bar(pos, v.recall_mean, w, yerr=v.recall_sd, color="#0072B2" if i == 0 else "white",
               edgecolor="#0072B2", hatch="" if i == 0 else "//", label=clf, capsize=2)
    # Put a tick at each variant.
    ax.set_xticks(np.arange(len(keep)))
    # Variant names, with the word minus moved to a new line.
    ax.set_xticklabels([k.replace(" minus ", "\nminus ") for k in keep], fontsize=8)
    # Label the y axis.
    ax.set_ylabel("web_attack recall (%)")
    # Figure title (exploratory).
    ax.set_title("Exploratory: removing Fwd IAT Min removes the detection of web_attack", fontsize=9, loc="left")
    # Add the legend.
    ax.legend(frameon=False)
    # Fit the layout.
    fig.tight_layout()
    # Save the appendix figure.
    fig.savefig(OUT / "figA1_web_attack_ablation.png", dpi=200)
    # Close the figure.
    plt.close(fig)

# ---------------------------------------------------------------- Tables
# Keep hidden-family rows at k = 10, 20 and 66 (the full set), without random subsets.
t = hid[hid.k.isin([10, 20, 66]) & (hid.method != "Random subset")].copy()
# Readable setting name: "All 66 features" for the baseline, otherwise method name and k.
t["setting"] = np.where(t.method == "Full-feature baseline", "All 66 features", t.method + " k=" + t.k.astype(str))
# List to collect table rows.
rows = []
# Loop over families.
for fam in FAMILIES:
    # Loop over classifiers.
    for clf in CLASSIFIERS:
        # Rows for this family and classifier.
        d = t[(t.hidden_family == fam) & (t.classifier == clf)]
        # Loop over those rows.
        for _, r in d.iterrows():
            # Add a row with recall as mean +/- SD, the false-alarm rate and the balanced accuracy, formatted as text.
            rows.append(dict(hidden_family=fam, classifier=clf, setting=r.setting,
                             recall=f"{r.recall_mean:.1f} +/- {r.recall_sd:.1f}", fpr=f"{r.fpr_mean:.2f}",
                             balanced_accuracy=f"{r.balanced_accuracy_mean:.1f}"))
# Turn the rows into a table.
tab = pd.DataFrame(rows)
# Save the table as CSV.
tab.to_csv(OUT / "table_main_k10_k20.csv", index=False)
# Open the Markdown table file for writing.
with open(OUT / "table_main_k10_k20.md", "w") as fh:
    # Write the table as plain text.
    fh.write(tab.to_string(index=False))

# Load the reading-rule table.
rr = pd.read_csv(AN / "lofo_reading_rule.csv")
# Count, for each family and measure, how often each result label occurs (all "... better" results grouped as "one is better").
rc = rr.assign(label=np.where(rr.result.str.contains("better"), "one is better", rr.result)).groupby(["hidden_family", "measure", "label"]).size().unstack(fill_value=0)
# Save the counts.
rc.to_csv(OUT / "table_reading_rule_counts.csv")
# Print where the outputs were saved.
print("Saved to", OUT)
# Print the names of the files in the figures folder.
print(sorted(p.name for p in OUT.iterdir()))
