"""LOFO step 3: tables and figures from the saved results of scripts 29 and 30 (no retraining).

Outputs (outputs/lofo/analysis/)
  lofo_round_composition.csv/.md      rows per round: training (by family), benign test, hidden, seen test, attack share
  lofo_summary.csv                    per round, classifier, method, k: mean and SD over model seeds (percent)
  lofo_random_percentiles.csv         where each method falls among the random subsets (position, NOT a p-value)
  lofo_reading_rule.csv               method vs method and method vs full set, hidden-family recall and balanced accuracy
  lofo_stability_summary.csv          within-round stability (Kuncheva) of each method at K_EVAL
  lofo_consensus_overlap.csv          overlap (Jaccard) of consensus subsets between rounds, per method and k
  lofo_hidden_recall_k20.png          hidden-family recall by round, method and classifier (k = 20)
Reading rule (same as script 27): A is "better" than B only if the seed-averaged gap exceeds the larger seed SD in
each classifier and the direction agrees under both classifiers.  It is a screening rule, not a significance test.
Usage: python scripts/31_lofo_analysis.py [--quick]
"""
# argparse reads the --quick option.
import argparse
# json reads the saved fold summaries and consensus subsets.
import json
# combinations makes all pairs (of methods, or of rounds).
from itertools import combinations

# numpy for numbers and medians.
import numpy as np
# pandas for the results tables.
import pandas as pd
# matplotlib is the plotting library.
import matplotlib
# Use the file-only Agg backend so figures can be saved without a screen.
matplotlib.use("Agg")
# pyplot is the plotting interface.
import matplotlib.pyplot as plt

# Shared settings from config.py.
import config
# Shared LOFO settings and helpers.
import lofo_common as lc

# Metric columns that get a mean and SD in the summary table (precision_eq and f1_eq are computed in main()).
MEASURES = ["recall", "fpr", "balanced_accuracy", "precision_eq", "f1_eq", "precision", "f1", "roc_auc"]


# Converts a fraction to a percentage rounded to 3 decimals.
def pct(x):
    # Multiply by 100 and round.
    return (x * 100).round(3)


# Builds every analysis table and the figure from saved results.
def main():
    # Command-line parser.
    ap = argparse.ArgumentParser()
    # Option: analyse the quick smoke-test outputs instead of the real ones.
    ap.add_argument("--quick", action="store_true")
    # Read the options.
    args = ap.parse_args()
    # Folder holding the results to analyse.
    base = config.OUTPUT_DIR / ("lofo_quick" if args.quick else "lofo")
    # Folder where the analysis files are written.
    out = base / "analysis"
    # Create it if missing.
    out.mkdir(parents=True, exist_ok=True)
    # Load every individual evaluation run saved by script 30.
    runs = pd.read_csv(base / "lofo_evaluation_runs.csv")
    # Equal-prior (1:1) precision and F1: what precision/F1 would be if hidden-family and benign test
    # flows were equally frequent.  Exact from recall and FPR; no resampling, so it is the same as
    # averaging over many balanced benign subsamples.  Comparable across rounds.
    # Denominator of equal-prior precision: recall + false-alarm rate; zero is turned into NaN to avoid dividing by zero.
    _den = (runs["recall"] + runs["fpr"]).replace(0, np.nan)
    # Equal-prior precision = recall / (recall + FPR), i.e. precision if attack and benign test flows were equally frequent.
    runs["precision_eq"] = runs["recall"] / _den
    # Equal-prior F1 from that precision and recall (NaN if both are zero).
    runs["f1_eq"] = 2 * runs["precision_eq"] * runs["recall"] / (runs["precision_eq"] + runs["recall"]).replace(0, np.nan)
    # Rounds that have saved fold information, in the fixed family order.
    folds = [f for f in lc.FAMILIES if (base / f / "fold_meta.json").exists()]

    # ---- composition
    # List to collect one composition row per round.
    comp = []
    # Loop over the rounds.
    for f in folds:
        # Load this round's fold summary.
        m = json.loads((base / f / "fold_meta.json").read_text())
        # Total attack flows in the training rows (everything except benign).
        attack_train = sum(v for k, v in m["dev_counts"].items() if k != "benign")
        # Add one row: training sizes and test sizes.
        comp.append(dict(Hidden_family=f, Train_benign=m["dev_counts"]["benign"], Train_attack=attack_train,
                         Train_attack_share_pct=round(100 * attack_train / m["dev_rows"], 1),
                         Train_by_family="; ".join(f"{k}={v:,}" for k, v in m["dev_counts"].items() if k != "benign"),
                         Benign_test=m["benign_test_rows"], Hidden_test=m["hidden_rows"],
                         Seen_attack_test=sum(m["seen_test_rows"].values()),
                         Hidden_share_of_hidden_plus_benign_pct=round(100 * m["hidden_rows"] / (m["hidden_rows"] + m["benign_test_rows"]), 1)))
    # Turn the rows into a table.
    comp = pd.DataFrame(comp)
    # Save the composition table as CSV.
    comp.to_csv(out / "lofo_round_composition.csv", index=False)
    # Save the same table as Markdown for the thesis.
    (out / "lofo_round_composition.md").write_text(lc.md_table(comp), encoding="utf-8")

    # ---- summary (method conditions: mean/SD over model seeds; random: pooled over draws)
    # Columns that identify one experimental condition.
    keys = ["hidden_family", "eval_set", "classifier", "method", "k"]
    # Aggregation spec; the first entry counts the runs in each group.
    agg = {"runs": ("seed", "size")}
    # For each metric...
    for c in MEASURES:
        # ...add its mean over runs...
        agg[f"{c}_mean"] = (c, "mean")
        # ...and its standard deviation over runs.
        agg[f"{c}_sd"] = (c, "std")
    # Group runs by condition and compute the aggregates.
    summ = runs.groupby(keys).agg(**agg).reset_index()
    # Loop over all summary columns.
    for c in summ.columns:
        # Pick the mean and SD columns.
        if c.endswith(("_mean", "_sd")):
            # Convert them to percent.
            summ[c] = pct(summ[c])
    # Save the summary table.
    summ.to_csv(out / "lofo_summary.csv", index=False)

    # ---- percentiles among random subsets (hidden family)
    # Keep only evaluations on the hidden family.
    hid = runs[runs.eval_set == "hidden"]
    # List to collect the percentile rows.
    rows = []
    # Loop over each round, classifier and k.
    for (f, clf, k), g in hid.groupby(["hidden_family", "classifier", "k"]):
        # The random-subset runs for this group.
        rnd = g[g.method == "Random subset"]
        # If there are none...
        if rnd.empty:
            # ...skip this group.
            continue
        # Loop over the four methods and the full-feature baseline.
        for method in list(lc.METHODS) + [lc.FULL_NAME]:
            # This method's runs in the group.
            mm = g[g.method == method]
            # If it has none...
            if mm.empty:
                # ...skip it.
                continue
            # Three measures are compared with the random subsets.
            for measure in ["recall", "balanced_accuracy", "roc_auc"]:
                # The method's average value over its runs.
                v = mm[measure].mean()
                # All random-subset values for this measure.
                r = rnd[measure].to_numpy()
                # Add a row with the method value, the min/median/max of random subsets (all in percent), their number, and the percentile.
                rows.append(dict(hidden_family=f, classifier=clf, k=k, method=method, measure=measure,
                                 method_value=round(v * 100, 3), random_min=round(r.min() * 100, 3),
                                 random_median=round(np.median(r) * 100, 3), random_max=round(r.max() * 100, 3),
                                 n_random=len(r), percentile=round(100 * np.mean(r <= v), 0)))
    # Save the table; the percentile is a position among random subsets, not a p-value.
    pd.DataFrame(rows).to_csv(out / "lofo_random_percentiles.csv", index=False)

    # ---- reading rule
    # Defines a helper that gives the seed-averaged mean and the SD across model seeds.
    def per_seed(g, measure):
        # Average the measure within each model seed (over any random draws).
        s = g.groupby("seed")[measure].mean()
        # Return the mean of those seed averages and their SD (0 if only one seed).
        return s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0
    # List to collect reading-rule rows.
    rr = []
    # The four methods plus the full-feature baseline, to be compared in pairs.
    conds = list(lc.METHODS) + [lc.FULL_NAME]
    # Loop over rounds.
    for f in folds:
        # Loop over the two measures used for the rule.
        for measure in ["recall", "balanced_accuracy"]:
            # Loop over subset sizes.
            for k in lc.K_EVAL:
                # Loop over every pair of conditions (A, B).
                for a, b in combinations(conds, 2):
                    # Holds the verdict for each classifier.
                    verdict = {}
                    # Loop over the classifiers present.
                    for clf in runs.classifier.unique():
                        # Hidden-family runs for this round and classifier.
                        g = hid[(hid.hidden_family == f) & (hid.classifier == clf)]
                        # Condition A at this k (the full-feature baseline has no k, so it is accepted at any k).
                        ga = g[(g.method == a) & ((g.k == k) | (a == lc.FULL_NAME))]
                        # Condition B in the same way.
                        gb = g[(g.method == b) & ((g.k == k) | (b == lc.FULL_NAME))]
                        # If either has no runs...
                        if ga.empty or gb.empty:
                            # ...skip this classifier.
                            continue
                        # Seed-averaged mean and SD for A.
                        ma, sa = per_seed(ga, measure)
                        # Seed-averaged mean and SD for B.
                        mb, sb = per_seed(gb, measure)
                        # Gap between A and B, and the larger of the two seed SDs.
                        gap, sd = ma - mb, max(sa, sb)
                        # The reading rule per classifier: A wins if the gap exceeds the larger SD, B wins if the reverse gap does, otherwise none; the gap is stored in percentage points.
                        verdict[clf] = ("A" if gap > sd else "B" if -gap > sd else "none", round(gap * 100, 3))
                    # If no classifier had data...
                    if not verdict:
                        # ...skip this pair.
                        continue
                    # List of the per-classifier verdicts.
                    flags = [v[0] for v in verdict.values()]
                    # With two classifiers, the verdicts agree and one condition is clearly ahead...
                    if len(flags) == 2 and flags[0] == flags[1] and flags[0] != "none":
                        # ...so report which one is better.
                        result = f"{a} better" if flags[0] == "A" else f"{b} better"
                    # Otherwise, if one classifier says A and the other says B...
                    elif "A" in flags and "B" in flags:
                        # ...report that the classifiers disagree.
                        result = "classifiers disagree"
                    # If neither classifier shows a clear gap...
                    elif all(x == "none" for x in flags):
                        # ...report no clear difference.
                        result = "no clear difference"
                    # The remaining case: only one classifier shows a clear gap.
                    else:
                        # Report that only one classifier passes.
                        result = "only one classifier passes"
                    # Add a result row with the pair, the verdict and the gaps for each classifier.
                    rr.append(dict(hidden_family=f, measure=measure, k=k, A=a, B=b, result=result,
                                   **{f"gap_{c}_pts": v[1] for c, v in verdict.items()}))
    # Save the reading-rule table (a screening rule, not a significance test).
    pd.DataFrame(rr).to_csv(out / "lofo_reading_rule.csv", index=False)

    # ---- stability and consensus overlap
    # Lists for the stability tables and the consensus subsets by round.
    st, cons = [], {}
    # Loop over rounds.
    for f in folds:
        # Load this round's stability table.
        s = pd.read_csv(base / f / "stability_by_k.csv")
        # Keep the evaluation k values and label them with the round.
        st.append(s[s.k.isin(lc.K_EVAL)].assign(hidden_family=f))
        # Load this round's consensus subsets.
        cons[f] = json.loads((base / f / "consensus_subsets.json").read_text())
    # Join the rounds, round to 3 decimals and save.
    pd.concat(st).round(3).to_csv(out / "lofo_stability_summary.csv", index=False)
    # List for the overlap rows.
    ov = []
    # Loop over the methods.
    for method, key in lc.METHODS.items():
        # Loop over the subset sizes.
        for k in lc.K_EVAL:
            # Loop over every pair of rounds.
            for f1, f2 in combinations(folds, 2):
                # The consensus subsets of the two rounds as sets.
                a, b = set(cons[f1][key][str(k)]), set(cons[f2][key][str(k)])
                # Add a row with the number of shared features and the Jaccard overlap.
                ov.append(dict(method=method, k=k, round_a=f1, round_b=f2, shared=len(a & b),
                               jaccard=round(len(a & b) / len(a | b), 3)))
    # Turn the rows into a table.
    ov = pd.DataFrame(ov)
    # Save the overlap table.
    ov.to_csv(out / "lofo_consensus_overlap.csv", index=False)

    # ---- figure: hidden-family recall at k = 20 (method means; random subsets as grey range)
    # The classifiers present in the results.
    clfs = list(runs.classifier.unique())
    # One recall panel per classifier, sharing the y axis.
    fig, axes = plt.subplots(1, len(clfs), figsize=(6.2 * len(clfs), 4.4), sharey=True, squeeze=False)
    # Bar names: the four methods and the full-feature baseline.
    names = list(lc.METHODS) + [lc.FULL_NAME]
    # Bar width so the bars of one round fit in a group.
    width = 0.8 / len(names)
    # Loop over classifiers and their panels.
    for ax, clf in zip(axes[0], clfs):
        # One bar series per method.
        for i, name in enumerate(names):
            # Collect recall values per round.
            vals = []
            # Loop over rounds.
            for f in folds:
                # Hidden-family runs for this round, classifier and method at k = 20 (any k for the full-feature baseline).
                g = hid[(hid.hidden_family == f) & (hid.classifier == clf) & (hid.method == name)
                        & ((hid.k == 20) | (name == lc.FULL_NAME))]
                # Mean recall in percent, or NaN if there are no runs.
                vals.append(100 * g.recall.mean() if len(g) else np.nan)
            # Draw this method's bars, offset within each group.
            ax.bar(np.arange(len(folds)) + i * width, vals, width, label=name)
        # Loop over rounds to draw the random-subset range.
        for j, f in enumerate(folds):
            # Random-subset runs at k = 20 for this round.
            g = hid[(hid.hidden_family == f) & (hid.classifier == clf) & (hid.method == "Random subset") & (hid.k == 20)]
            # If there are some...
            if len(g):
                # ...draw dotted lines at their lowest and highest recall.
                ax.hlines([100 * g.recall.min(), 100 * g.recall.max()], j - 0.05, j + 0.85, color="grey", lw=0.8, ls=":")
        # Place round labels at the centre of each group.
        ax.set_xticks(np.arange(len(folds)) + 0.4 - width / 2)
        # Write the round names, tilted.
        ax.set_xticklabels(folds, rotation=20)
        # Panel title with classifier and k.
        ax.set_title(f"{clf}, k = 20")
        # Remove the top and right box lines.
        ax.spines[["top", "right"]].set_visible(False)
    # Y-axis label on the first panel.
    axes[0][0].set_ylabel("Recall on the hidden family (%)")
    # Legend on the first panel.
    axes[0][0].legend(frameon=False, fontsize=7.5)
    # Overall figure title.
    fig.suptitle("Recall on the attack family left out of selection and training (dotted: range of random subsets)")
    # Fit the layout.
    fig.tight_layout()
    # Save the figure.
    fig.savefig(out / "lofo_hidden_recall_k20.png", dpi=200)

    # Summary rows to print: hidden-family evaluation at the evaluation k values plus k = 66 (assumed to be the full-feature count).
    show = summ[(summ.eval_set == "hidden") & (summ.k.isin(lc.K_EVAL + [66]))][
        ["hidden_family", "classifier", "method", "k", "recall_mean", "recall_sd", "fpr_mean", "balanced_accuracy_mean"]]
    # Print the composition table.
    print(comp.to_string(index=False))
    # Print the key results.
    print(show.to_string(index=False))
    # Print where the outputs were saved.
    print("Saved to", out)


# Run main() only when the file is executed directly.
if __name__ == "__main__":
    # Start the analysis.
    main()
