"""Formal check of the reading rule on the saved design-v2 results (no model is trained).

Reading rule (frozen before the results): method A is called "better" than B on a measure only if
  (1) the seed-averaged gap exceeds the LARGER of the two seed standard deviations, in a given classifier, and
  (2) the direction is the same under both classifiers, and both pass (1).
Anything else is reported as "no clear difference" (or "mixed" when the two classifiers disagree).
This is a descriptive screening rule, not a significance test: five seeds, one fixed test set.

Comparisons: every pair of the four selection methods, and every method against the full 66-feature model,
at each k, for Wednesday and Friday DDoS, on the primary measures (recall, false-positive rate, balanced accuracy).
FPR: lower is better. ROC-AUC is added as a supporting measure.
Friday Morning and PortScan (unseen attack families) are not screened here.

Reads  outputs/evaluation/v2_evaluation_runs.csv
Writes outputs/evaluation/v2_reading_rule_pairs.csv and v2_reading_rule_summary.csv
"""
# itertools.combinations lists every pair of methods
import itertools
# pandas for tables
import pandas as pd
# project paths and constants
import config

# all saved runs of design v2 (script 23): one row per classifier, method, k, seed, data set
runs = pd.read_csv(config.EVALUATION_DIR / "v2_evaluation_runs.csv")
# label of the full 66-feature reference model
FULL = "Full-feature baseline (66)"
# the four selection methods
METHODS = ["Mutual Information", "Permutation importance", "Gini importance", "RFE (Random Forest)"]
# measures screened; the number says whether higher (+1) or lower (-1) is better (lower FPR is better)
MEASURES = {"recall": 1, "fpr": -1, "balanced_accuracy": 1, "roc_auc": 1}   # +1 higher is better
# the two test sets screened
DATASETS = ["wednesday_outer_test", "friday_ddos"]

# mean and SD across seeds of each measure, for every data set, classifier, method and k
agg = (runs[runs.dataset.isin(DATASETS)].groupby(["dataset", "classifier", "method", "k"])[list(MEASURES)]
       .agg(["mean", "std"]))
# subset sizes present for the selection methods (the full model has no k list)
ks = sorted(runs[runs.method != FULL].k.unique())


# applies the reading rule to method A (size k_a) versus method B (size k_b) on one measure
def verdict(ds, measure, sign, a, b, k_a, k_b):
    # out collects the result values; signs collects one direction per classifier
    out, signs = {}, []
    # check the rule separately in each classifier
    for clf in ["Random Forest", "XGBoost"]:
        # seed mean and seed SD of A in this classifier
        ma, sa = agg.loc[(ds, clf, a, k_a), (measure, "mean")], agg.loc[(ds, clf, a, k_a), (measure, "std")]
        # seed mean and seed SD of B in this classifier
        mb, sb = agg.loc[(ds, clf, b, k_b), (measure, "mean")], agg.loc[(ds, clf, b, k_b), (measure, "std")]
        # gap in percentage points, signed so that positive means A is better (sign flips for FPR)
        gap = (ma - mb) * sign * 100
        # rule (1): the absolute seed-averaged gap must exceed the larger of the two seed SDs
        passes = abs(ma - mb) > max(sa, sb)
        # store the gap for this classifier
        out[f"gap_{clf}"] = round(gap, 3)
        # store the larger seed SD (in percentage points) the gap had to beat
        out[f"sd_{clf}"] = round(max(sa, sb) * 100, 3)
        # record direction: +1 if A better, -1 if B better, but 0 when the gap does not pass the rule
        signs.append((1 if gap > 0 else -1) if passes else 0)
    # both classifiers pass and point the same way: rule (2) is met
    if signs[0] != 0 and signs[0] == signs[1]:
        # report which method is better
        out["verdict"] = "A better" if signs[0] > 0 else "B better"
    # one classifier says A better, the other B better
    elif signs[0] * signs[1] == -1:
        # label as a disagreement between classifiers
        out["verdict"] = "mixed (classifiers disagree)"
    # only one classifier passes the gap rule
    elif signs[0] != 0 or signs[1] != 0:
        # label as mixed since the other classifier shows no clear gap
        out["verdict"] = "mixed (only one classifier passes)"
    # neither classifier passes
    else:
        # so no clear difference
        out["verdict"] = "no clear difference"
    # return the gap values and verdict
    return out


# list of result rows, one per comparison
rows = []
# loop over the two test sets
for ds in DATASETS:
    # loop over the measures and their direction sign
    for measure, sign in MEASURES.items():
        # loop over subset sizes
        for k in ks:
            # every pair of different selection methods
            for a, b in itertools.combinations(METHODS, 2):
                # add a row describing a method-vs-method comparison, with the verdict at the same k
                rows.append(dict(dataset=ds, measure=measure, k=k, comparison="method vs method", A=a, B=b,
                                 **verdict(ds, measure, sign, a, b, k, k)))
            # each selection method against the full-feature model
            for a in METHODS:
                # add a row describing a method-vs-full comparison
                rows.append(dict(dataset=ds, measure=measure, k=k, comparison="method vs full 66", A=a, B=FULL,
                                 **verdict(ds, measure, sign, a, FULL, k, 66)))
# table of all comparisons
pairs = pd.DataFrame(rows)
# save the pair-level results
pairs.to_csv(config.EVALUATION_DIR / "v2_reading_rule_pairs.csv", index=False)
# count how many comparisons got each verdict, per data set, measure and comparison type
summary = (pairs.groupby(["dataset", "measure", "comparison", "verdict"]).size().unstack(fill_value=0).reset_index())
# save the summary counts
summary.to_csv(config.EVALUATION_DIR / "v2_reading_rule_summary.csv", index=False)
# print the summary
print(summary.to_string(index=False))
