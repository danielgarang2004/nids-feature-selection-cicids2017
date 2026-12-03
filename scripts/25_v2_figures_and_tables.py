"""Figures and tables for design v2 (reads SAVED results only; no model is trained; runs in seconds).

Inputs (written by scripts 22, 23 and 24)
  outputs/stability/stability_by_k_4methods.csv          (script 22; its own figure is already made by script 22)
  outputs/evaluation/v2_evaluation_runs.csv              one row per classifier / method / k / seed / data set
  outputs/evaluation/v2_random_baseline_comparison.csv   position of each method inside the random draws

Outputs (outputs/figures/ and outputs/figures/tables/); numbering follows Chapter 4 and the research questions
  RQ1 (stability)           Fig 4.1  stability_by_k_4methods.png         (made by script 22, not here)
  RQ2 (subsets vs full set) Fig 4.2  fig_4_2_wednesday_balanced_accuracy_by_k.png
                            Fig 4.3  fig_4_3_friday_ddos_roc_auc_by_k.png
                            Fig 4.4  fig_4_4_friday_ddos_recall_by_k.png  (recall under the default decision rule predict())
                            Each: Random Forest (left) and XGBoost (right); one dot per seed 2026-2030,
                            line = seed mean, dashed line = full 66-feature model.
  RQ3 (subsets vs random)   Fig 4.5  fig_4_5_percentiles_friday_ddos_roc_auc.png
                            Appendix figA_confusion_wednesday.png, figA_confusion_friday_ddos.png (seed 2026, k=20, both classifiers)
                            Appendix figA_other_days_roc_auc_by_k.png  (Friday Morning and PortScan)
                            Appendix figA_percentiles_wednesday_balanced_accuracy.png
                                     figA_percentiles_friday_ddos_recall.png
                            Position of each method inside the 10 random draws of the same size
                            (0 = below every draw, 100 = at or above the best draw; NOT a p-value).
  Tables                    table_v2_performance_by_k, table_v2_friday_other_days,
                            table_v2_random_baseline_percentiles (.csv and .md)

Run from the scripts folder:  %run "../scripts/25_v2_figures_and_tables.py"
"""
# numpy for arrays and positions
import numpy as np
# pandas for tables
import pandas as pd
# matplotlib is imported first so the backend can be chosen
import matplotlib
# non-interactive backend: figures are only saved to files
matplotlib.use("Agg")
# pyplot for drawing
import matplotlib.pyplot as plt

# project paths and constants
import config

# subset sizes tested
K_VALUES = [5, 10, 15, 20, 30, 40, 50]
# the four selection methods, in plotting order
METHODS = ["Mutual Information", "Permutation importance", "Gini importance", "RFE (Random Forest)"]
# fixed colour per method so all figures match
COLORS = {"Mutual Information": "#20808D", "Permutation importance": "#A84B2F",
          "Gini importance": "#6B4E9B", "RFE (Random Forest)": "#C28A00"}
# fixed marker shape per method (readable without colour)
MARKERS = {"Mutual Information": "o", "Permutation importance": "s",
           "Gini importance": "^", "RFE (Random Forest)": "D"}
# label of the full-feature reference condition
FULL = "Full-feature baseline (66)"
# the two classifiers, one panel each
CLASSIFIERS = ["Random Forest", "XGBoost"]
# (test set, metric, axis label) triples for the three panels
PANELS = [("wednesday_outer_test", "balanced_accuracy", "Wednesday outer test:\nbalanced accuracy (%)"),
          ("friday_ddos", "recall", "Friday DDoS:\nattack recall (%)"),
          ("friday_ddos", "roc_auc", "Friday DDoS:\nROC-AUC (%)")]
# clean grid style for all figures
plt.style.use("seaborn-v0_8-whitegrid")


# converts a DataFrame to a Markdown table string
def md_table(df):
    # column headers as text
    cols = [str(c) for c in df.columns]
    # header row plus the separator row of the Markdown table
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    # go through the data rows
    for _, r in df.iterrows():
        # add one Markdown row per data row; missing values are shown as empty
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.tolist()) + " |")
    # join all lines into one string and return it
    return "\n".join(lines)


# saves a table as both CSV and Markdown
def save_table(df, name):
    # tables folder inside the figures folder
    tables = config.FIGURES_DIR / "tables"
    # make sure that folder exists
    tables.mkdir(parents=True, exist_ok=True)
    # write the CSV version
    df.to_csv(tables / f"{name}.csv", index=False)
    # write the Markdown version
    (tables / f"{name}.md").write_text(md_table(df), encoding="utf-8")


# loads all saved runs of script 23
def load_runs():
    # the main run table (one row per classifier, method, k, seed, data set)
    runs = pd.read_csv(config.EVALUATION_DIR / "v2_evaluation_runs.csv")
    # the metric columns that are stored as fractions
    for c in ["recall", "fpr", "balanced_accuracy", "precision", "f1", "accuracy", "roc_auc"]:
        # convert to percent for plotting and tables
        runs[c] = runs[c] * 100
    # return the table
    return runs


FIGURES = [  # (file name, data set, measure, figure number, short title)
    # figure 4.2: Wednesday balanced accuracy by k
    ("fig_4_2_wednesday_balanced_accuracy_by_k", "wednesday_outer_test", "balanced_accuracy",
     "Figure 4.2", "Wednesday outer test: balanced accuracy (%) by number of selected features"),
    # figure 4.3: Friday DDoS ROC-AUC by k
    ("fig_4_3_friday_ddos_roc_auc_by_k", "friday_ddos", "roc_auc",
     "Figure 4.3", "Friday DDoS: ROC-AUC (%) by number of selected features"),
    # figure 4.4: Friday DDoS recall by k
    ("fig_4_4_friday_ddos_recall_by_k", "friday_ddos", "recall",
     "Figure 4.4", "Friday DDoS: attack recall (%), default decision rule, by number of selected features"),
]
HEATMAPS = [  # (file name, data set, measure, title)
    # heatmap of percentile positions: Friday DDoS ROC-AUC
    ("fig_4_5_percentiles_friday_ddos_roc_auc", "friday_ddos", "roc_auc", "Friday DDoS ROC-AUC"),
    # appendix heatmap: Wednesday balanced accuracy
    ("figA_percentiles_wednesday_balanced_accuracy", "wednesday_outer_test", "balanced_accuracy",
     "Wednesday balanced accuracy"),
    # appendix heatmap: Friday DDoS recall
    ("figA_percentiles_friday_ddos_recall", "friday_ddos", "recall", "Friday DDoS recall"),
]


# draws one performance-by-k figure: dots per seed, lines through seed means
def performance_figure(runs, name, ds, metric, title):
    # two panels (Random Forest, XGBoost) sharing the y axis
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    # x position of each k (equally spaced, regardless of k value)
    xpos = {k: i for i, k in enumerate(K_VALUES)}
    # small horizontal shift per method so overlapping dots stay visible
    offsets = dict(zip(METHODS, np.linspace(-0.27, 0.27, len(METHODS))))
    # one panel per classifier
    for ax, clf in zip(axes, CLASSIFIERS):
        # runs of this classifier on this data set
        d = runs[(runs.classifier == clf) & (runs.dataset == ds)]
        # metric values of the full-feature model
        full = d[d.method == FULL][metric]
        # dashed horizontal line = mean of the full 66-feature model over seeds
        ax.axhline(full.mean(), color="#4D4D4D", ls="--", lw=1.2, label="Full 66 features (seed mean)")
        # one line and dot set per method
        for m in METHODS:
            # this method's runs
            g = d[d.method == m]
            # seed-mean metric at each k, in k order
            means = g.groupby("k")[metric].mean().reindex(K_VALUES)
            # line joining the seed means across k
            ax.plot([xpos[k] + offsets[m] for k in K_VALUES], means.values, color=COLORS[m], lw=1.3, alpha=0.7)
            # for each k...
            for k in K_VALUES:
                # ...the individual seed values of the metric
                v = g[g.k == k][metric].to_numpy()
                # one dot per seed, spread by a tiny jitter around the method's x position
                ax.scatter(np.full(len(v), xpos[k] + offsets[m]) + np.linspace(-0.03, 0.03, len(v)), v, s=22,
                           color=COLORS[m], marker=MARKERS[m], edgecolor="white", linewidth=0.4, zorder=3,
                           label=m if (k == K_VALUES[0] and clf == CLASSIFIERS[0]) else None)
        # x ticks at equally spaced positions
        ax.set_xticks(range(len(K_VALUES)))
        # label ticks with the k values
        ax.set_xticklabels([str(k) for k in K_VALUES])
        # x axis label
        ax.set_xlabel("Number of selected features k")
        # panel title = classifier name
        ax.set_title(clf, fontsize=11)
        # hide top and right frame lines
        ax.spines[["top", "right"]].set_visible(False)
    # balanced accuracy needs a zoomed y axis; other measures use the 0-100 range
    if metric == "balanced_accuracy":
        axes[0].set_ylim(94, 100.2)          # starts at 94 so the differences at k >= 15 stay visible
        # text noting the zoomed axis
        note = "y-axis starts at 94"
    # other measures:
    else:
        # y range just beyond 0-100
        axes[0].set_ylim(-3, 103)
        # text noting that dots are single seeds
        note = "each dot is one seed"
    # y label taken from the figure title text (part between the first ': ' and ' by ')
    axes[0].set_ylabel(title.split(" by ")[0].split(": ")[1].rstrip(","))
    # legend entries collected from the left panel
    handles, labels = axes[0].get_legend_handles_labels()
    # one shared legend at the bottom of the figure
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    # overall title with the axis note
    fig.suptitle(f"{title} ({note}; lines join seed means)", fontsize=11)
    # leave room for the legend and title
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    # save the figure as a 200 dpi PNG
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=200)
    # close the figure to free memory
    plt.close(fig)


# draws the percentile heatmaps (method position among random subsets)
def percentile_figure(comp, name, ds, metric, title):
    # two panels, one per classifier
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    # one panel per classifier
    for ax, clf in zip(axes, CLASSIFIERS):
        # comparison rows for this classifier, data set and metric, indexed by k
        d = comp[(comp.classifier == clf) & (comp.dataset == ds) & (comp.metric == metric)].set_index("k")
        # matrix of percentiles: rows = methods, columns = k
        mat = np.array([[d.loc[k, f"{m} percentile"] for k in K_VALUES] for m in METHODS], dtype=float)
        # colour-coded matrix from 0 to 100
        ax.imshow(mat, cmap="viridis", vmin=0, vmax=100, aspect="auto")
        # write the number in each cell: rows are methods...
        for i in range(len(METHODS)):
            # ...columns are k values
            for j in range(len(K_VALUES)):
                # percentile as a whole number centred in the cell
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if mat[i, j] < 60 else "black")
        # x ticks at the cell centres
        ax.set_xticks(range(len(K_VALUES)))
        # label ticks with the k values
        ax.set_xticklabels([str(k) for k in K_VALUES])
        # y ticks at the cell centres
        ax.set_yticks(range(len(METHODS)))
        # label rows with the method names
        ax.set_yticklabels(METHODS, fontsize=9)
        # x axis label
        ax.set_xlabel("Number of selected features k")
        # panel title = classifier name
        ax.set_title(clf, fontsize=11)
        # no grid lines over the heatmap
        ax.grid(False)
    # overall title explaining the percentile (not a p-value)
    fig.suptitle(f"{title}: position of each consensus subset among 10 random subsets of the same size\n"
                 "(0 = below every random draw; 100 = at or above the best draw; not a p-value)", fontsize=10.5)
    # leave room for the title
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    # save the figure as a 200 dpi PNG
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=200)
    # close the figure to free memory
    plt.close(fig)


# appendix figure: ROC-AUC by k on the other test files
def other_days_figure(runs):
    """Appendix: ROC-AUC by k on the two Friday files whose attack families are unseen in training."""
    # candidate files with display names
    days = [("friday_morning", "Friday Morning (botnet)"), ("friday_portscan", "Friday PortScan")]
    # keep only the files that exist in the runs table
    days = [(ds, nm) for ds, nm in days if (runs.dataset == ds).any()]
    # grid: one row per file, two columns (the two classifiers)
    fig, axes = plt.subplots(len(days), 2, figsize=(12, 4 * len(days)), sharex=True, sharey=True)
    # x position of each k
    xpos = {k: i for i, k in enumerate(K_VALUES)}
    # horizontal shift per method to avoid overlap
    offsets = dict(zip(METHODS, np.linspace(-0.27, 0.27, len(METHODS))))
    # loop over files (rows of the grid)
    for r, (ds, dname) in enumerate(days):
        # loop over classifiers (columns of the grid)
        for c, clf in enumerate(CLASSIFIERS):
            # the panel for this file and classifier
            ax = axes[r, c]
            # runs of this classifier on this file
            d = runs[(runs.classifier == clf) & (runs.dataset == ds)]
            # dashed line = mean ROC-AUC of the full 66-feature model
            ax.axhline(d[d.method == FULL].roc_auc.mean(), color="#4D4D4D", ls="--", lw=1.2,
                       label="Full 66 features (seed mean)")
            # dotted line at 50 = chance-level ROC-AUC
            ax.axhline(50, color="#999999", ls=":", lw=1, label="Chance (50)")
            # one line and dot set per method
            for m in METHODS:
                # this method's runs
                g = d[d.method == m]
                # seed-mean ROC-AUC at each k, in k order
                means = g.groupby("k").roc_auc.mean().reindex(K_VALUES)
                # line joining the seed means across k
                ax.plot([xpos[k] + offsets[m] for k in K_VALUES], means.values, color=COLORS[m], lw=1.3, alpha=0.7)
                # for each k...
                for k in K_VALUES:
                    # ...the individual seed ROC-AUC values
                    v = g[g.k == k].roc_auc.to_numpy()
                    # one dot per seed, spread by a tiny jitter
                    ax.scatter(np.full(len(v), xpos[k] + offsets[m]) + np.linspace(-0.03, 0.03, len(v)), v, s=20,
                               color=COLORS[m], marker=MARKERS[m], edgecolor="white", linewidth=0.4, zorder=3,
                               label=m if (r == 0 and c == 0 and k == K_VALUES[0]) else None)
            # panel title: file and classifier
            ax.set_title(f"{dname} - {clf}", fontsize=10.5)
            # x ticks at equally spaced positions
            ax.set_xticks(range(len(K_VALUES)))
            # label ticks with the k values
            ax.set_xticklabels([str(k) for k in K_VALUES])
            # hide top and right frame lines
            ax.spines[["top", "right"]].set_visible(False)
            # only the bottom row gets an x label
            if r == len(days) - 1:
                # x axis label
                ax.set_xlabel("Number of selected features k")
            # only the left column gets a y label
            if c == 0:
                # y axis label
                ax.set_ylabel("ROC-AUC (%)")
    # lower y limit: smallest AUC shown, rounded down to a multiple of 5, minus 5, but not below 0
    ylo = max(0, np.floor(runs[runs.dataset.isin([d for d, _ in days])].roc_auc.min() / 5) * 5 - 5)
    # apply the limits (shared across panels) up to 101
    axes[0, 0].set_ylim(ylo, 101)
    # legend entries from the top-left panel
    h, l = axes[0, 0].get_legend_handles_labels()
    # one shared legend at the bottom of the figure
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9)
    # overall title
    fig.suptitle("Appendix: ROC-AUC (%) on files whose attack families are not seen in training "
                 "(each dot is one seed; lines join seed means)", fontsize=11)
    # leave room for the legend (scaled by the number of rows) and the title
    fig.tight_layout(rect=(0, 0.05 * 2 / len(days), 1, 0.97))
    # save the figure as a 200 dpi PNG
    fig.savefig(config.FIGURES_DIR / "figA_other_days_roc_auc_by_k.png", dpi=200)
    # close the figure to free memory
    plt.close(fig)


# appendix figure: confusion matrices of one seed for the full model and four methods
def confusion_figure(runs, ds, name, title, k=20, seed=2026):
    """Appendix: confusion matrices, seed 2026, k=20, full model + four methods, both classifiers.
    Cell text = count and row percentage. Counts are read from the saved runs (no training)."""
    # columns: the full 66-feature model, then the four methods at the chosen k
    cols = [(FULL, 66)] + [(m, k) for m in METHODS]
    # grid: one row per classifier, one column per condition
    fig, axes = plt.subplots(2, len(cols), figsize=(15, 6.2))
    # loop over classifiers (rows)
    for r, clf in enumerate(CLASSIFIERS):
        # loop over conditions (columns); kk is the k of that condition
        for c, (m, kk) in enumerate(cols):
            # the panel for this classifier and condition
            ax = axes[r, c]
            # select the single run for this classifier, data set, method, k and seed
            g = runs[(runs.classifier == clf) & (runs.dataset == ds) & (runs.method == m) & (runs.k == kk)
                     & (runs.seed == seed)]
            # the first (only) matching row
            row = g.iloc[0]
            # 2x2 confusion counts: [[TN, FP], [FN, TP]]
            mat = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=float)
            # row percentages: share of each true class
            pct = mat / mat.sum(axis=1, keepdims=True) * 100
            # colour by the row percentage
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            # write numbers in each of the 4 cells: rows...
            for i in range(2):
                # ...and columns
                for j in range(2):
                    # cell text = count and row percentage
                    ax.text(j, i, f"{int(mat[i, j]):,}\n{pct[i, j]:.1f}%", ha="center", va="center", fontsize=8.5,
                            color="white" if pct[i, j] > 55 else "black")
            # x ticks at the two predicted classes
            ax.set_xticks([0, 1])
            # label the predicted classes
            ax.set_xticklabels(["pred. benign", "pred. attack"], fontsize=8)
            # y ticks at the two true classes
            ax.set_yticks([0, 1])
            # label the true classes on the first column only
            ax.set_yticklabels(["true benign", "true attack"] if c == 0 else ["", ""], fontsize=8)
            # no grid lines
            ax.grid(False)
            # short panel label: Full 66 or method name with k
            lab = "Full 66" if m == FULL else f"{m.split(' (')[0]}, k={kk}"
            # panel title = classifier and label
            ax.set_title(f"{clf}\n{lab}", fontsize=9)
    # overall title
    fig.suptitle(f"{title}: confusion matrices, seed {seed} (single run; cell = count and share of the true class)",
                 fontsize=11)
    # leave room for the title
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3.0)
    # save the figure as a 200 dpi PNG
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=200)
    # close the figure to free memory
    plt.close(fig)


# table of mean +- SD over seeds for the two main data sets
def performance_table(runs):
    # list of table rows
    rows = []
    # each classifier
    for clf in CLASSIFIERS:
        # each of the two main data sets
        for ds in ["wednesday_outer_test", "friday_ddos"]:
            # runs for this classifier and data set
            d = runs[(runs.classifier == clf) & (runs.dataset == ds)]
            # full model first, then the four methods
            for m in [FULL] + METHODS:
                # the full model has only k = 66; methods use all k values
                for k in ([66] if m == FULL else K_VALUES):
                    # runs for this method and k
                    g = d[(d.method == m) & (d.k == k)]
                    # skip combinations that were not run
                    if g.empty:
                        # go to the next combination
                        continue
                    # start the row with identifiers and the number of seeds
                    row = dict(Classifier=clf, Dataset=ds, Method=m, k=k, Seeds=g.seed.nunique())
                    # for each metric...
                    for col, label in [("recall", "Recall"), ("fpr", "FPR"), ("balanced_accuracy", "Balanced acc."),
                                       ("roc_auc", "ROC-AUC")]:
                        # ...store 'mean +- SD' over seeds (sample SD, ddof=1)
                        row[label] = f"{g[col].mean():.2f} +- {g[col].std(ddof=1):.2f}"
                    # add the finished row
                    rows.append(row)
    # save the table
    save_table(pd.DataFrame(rows), "table_v2_performance_by_k")


# table for the files other than Wednesday and Friday DDoS
def other_days_table(runs):
    # list of table rows
    rows = []
    # each classifier
    for clf in CLASSIFIERS:
        # each of the other files
        for ds in ["friday_morning", "friday_portscan"]:
            # runs for this classifier and file
            d = runs[(runs.classifier == clf) & (runs.dataset == ds)]
            # full model first, then the four methods
            for m in [FULL] + METHODS:
                # the full model has only k = 66; methods use all k values
                for k in ([66] if m == FULL else K_VALUES):
                    # runs for this method and k
                    g = d[(d.method == m) & (d.k == k)]
                    # skip combinations that were not run
                    if g.empty:
                        # go to the next combination
                        continue
                    # one row with recall and ROC-AUC as mean +- SD over seeds, plus the lowest and highest AUC
                    rows.append(dict(Classifier=clf, Dataset=ds, Method=m, k=k,
                                     Recall=f"{g.recall.mean():.2f} +- {g.recall.std(ddof=1):.2f}",
                                     ROC_AUC=f"{g.roc_auc.mean():.1f} +- {g.roc_auc.std(ddof=1):.1f}",
                                     AUC_min=round(g.roc_auc.min(), 1), AUC_max=round(g.roc_auc.max(), 1)))
    # save the table
    save_table(pd.DataFrame(rows), "table_v2_friday_other_days")


# table of percentile positions among the random subsets
def percentile_table(comp):
    # columns kept first: description of the comparison and the random-draw spread
    keep = ["classifier", "dataset", "metric", "k", "draws", "random_min", "random_mean", "random_max"]
    # for each method...
    for m in METHODS:
        # ...add its mean and percentile columns
        keep += [f"{m} mean", f"{m} percentile"]
    # keep those columns, round to 2 decimals and save
    save_table(comp[keep].round(2), "table_v2_random_baseline_percentiles")


# builds every figure and table
def main():
    # load the evaluation runs
    runs = load_runs()
    # load the method-vs-random comparison from script 24
    comp = pd.read_csv(config.EVALUATION_DIR / "v2_random_baseline_comparison.csv")
    # performance-by-k figures 4.2 to 4.4
    for name, ds, metric, _, title in FIGURES:
        # draw one figure
        performance_figure(runs, name, ds, metric, title)
    # percentile heatmaps
    for name, ds, metric, title in HEATMAPS:
        # draw one heatmap
        percentile_figure(comp, name, ds, metric, title)
    # appendix figure for the other test files
    other_days_figure(runs)
    # appendix confusion matrices for Wednesday
    confusion_figure(runs, "wednesday_outer_test", "figA_confusion_wednesday", "Wednesday outer test")
    # appendix confusion matrices for Friday DDoS
    confusion_figure(runs, "friday_ddos", "figA_confusion_friday_ddos", "Friday DDoS")
    # performance table
    performance_table(runs)
    # other-days table
    other_days_table(runs)
    # percentile table
    percentile_table(comp)
    # report where the outputs were written
    print("Written to", config.FIGURES_DIR)
    # list the performance figures (only the file name is needed)
    for name, *_ in FIGURES:
        # print its file name
        print("  ", name + ".png")
    # list the heatmap figures
    for name, *_ in HEATMAPS:
        # print its file name
        print("  ", name + ".png")
    # print the other-days figure name
    print("   figA_other_days_roc_auc_by_k.png")
    # print the confusion figure names
    print("   figA_confusion_wednesday.png, figA_confusion_friday_ddos.png")
    # list the tables written
    for name in ["table_v2_performance_by_k", "table_v2_friday_other_days", "table_v2_random_baseline_percentiles"]:
        # print the table file names
        print("  tables/" + name + ".csv / .md")


# run main() only when executed as a script
if __name__ == "__main__":
    # start the job
    main()
