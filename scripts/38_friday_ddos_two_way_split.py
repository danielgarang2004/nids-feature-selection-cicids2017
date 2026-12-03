"""Step 38: Friday DDoS results with and without the one-way flows (exploratory, decided after the audit).

About 36% of the Friday DDoS attack flows have no backward packet ("one-way" flows) and are almost never detected
(scripts 16 and 36), so the recall on the whole file is capped near 63.5%.  This script asks what the comparison of
the subsets looks like on the flows that DO have backward packets ("two-way" flows), where that cap does not apply.

Models: the full-feature baseline, the consensus subsets of the four methods and the random subsets of the baseline,
at the sizes in --k (default 10 and 20), for both classifiers and the five model seeds of script 23.  The models are
trained exactly as in script 23 (same development rows, same settings) and scored on the Friday DDoS file only.
Nothing here changes an earlier result.

Groups of the Friday DDoS file:
  two-way flows : Total Backward Packets > 0 (attack and benign)
  one-way flows : Total Backward Packets == 0 (attack and benign)
Measures per model: recall and false-positive rate on each group, and on the whole file (a check against script 23).

Usage (project root):  python scripts/38_friday_ddos_two_way_split.py   [--k 10 20] [--classifiers rf xgb] [--quick 20000]
Output: outputs/evaluation/friday_ddos_two_way_runs.csv (one row per model) and friday_ddos_two_way_summary.csv
Saves after every model and skips models that are already saved, so an interrupted run can be restarted.
"""
# argparse reads the command-line options.
import argparse
# json reads the saved consensus and random subsets.
import json
# time measures run time for progress messages.
import time

# numpy handles arrays.
import numpy as np
# pandas holds the tables.
import pandas as pd

# Shared paths and settings (also used by script 23).
import config
# Model construction and the file loader of script 23 are reused so that the models are identical.
import importlib
# Script 23 is loaded as a module because its file name starts with a number.
s23 = importlib.import_module("23_evaluate_4methods_2classifiers")

# The Friday file examined here.
FRIDAY = "friday_ddos"
# The column that counts backward packets.
BWD = "Total Backward Packets"


# Counts the confusion matrix of one group and returns recall and false-positive rate (NaN when a class is absent).
def group_rates(y, pred, mask):
    # Labels and predictions of the flows in the group.
    yg, pg = y[mask], pred[mask]
    # True positives, false negatives, false positives and true negatives.
    tp = int(((yg == 1) & (pg == 1)).sum()); fn = int(((yg == 1) & (pg == 0)).sum())
    # False positives and true negatives.
    fp = int(((yg == 0) & (pg == 1)).sum()); tn = int(((yg == 0) & (pg == 0)).sum())
    # Recall is TP / (TP + FN) and the false-positive rate is FP / (FP + TN).
    return dict(TP=tp, FN=fn, FP=fp, TN=tn,
                recall=tp / (tp + fn) if (tp + fn) else float("nan"),
                fpr=fp / (fp + tn) if (fp + tn) else float("nan"))


# Runs all models.
def main():
    # Command-line options.
    ap = argparse.ArgumentParser()
    # Subset sizes to evaluate.
    ap.add_argument("--k", type=int, nargs="*", default=[10, 20])
    # Classifiers to run (short codes of script 23).
    ap.add_argument("--classifiers", nargs="*", choices=list(s23.CLASSIFIERS), default=list(s23.CLASSIFIERS))
    # Smoke test on a sample of this many rows per data set.
    ap.add_argument("--quick", type=int, default=None)
    # Parse the options.
    args = ap.parse_args()
    # Classifier names.
    classifiers = [s23.CLASSIFIERS[c] for c in args.classifiers]
    # Smoke-test results go to separate files.
    suffix = "_quick" if args.quick else ""

    # Consensus subsets written by script 22 and random subsets written by script 19.
    consensus = json.loads((config.STABILITY_DIR / "consensus_subsets_by_k.json").read_text())
    # The random subsets (keys like "k20_draw3").
    randoms = json.loads((config.EVALUATION_DIR / "random_subset_baseline_subsets.json").read_text())

    # Cleaned Wednesday data (training) and the Friday DDoS file (test).
    wed = s23.load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # Feature names: every column except the label.
    feats = [c for c in wed.columns if c != "target"]
    # Development rows of the outer split.
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # Training features and labels.
    Xd, yd = wed[feats].iloc[dev], wed["target"].astype("int8").iloc[dev]
    # The Friday DDoS file.
    fri = s23.load(config.PROCESSED_DIR / f"{FRIDAY}_clean.parquet")
    # Test features and labels.
    Xf, yf = fri[feats], fri["target"].astype("int8")
    # Smoke test: use small random samples.
    if args.quick:
        # Fixed generator so that the sample is reproducible.
        rng = np.random.default_rng(0)
        # Sample of the training rows.
        i = np.sort(rng.choice(len(Xd), size=min(args.quick, len(Xd)), replace=False)); Xd, yd = Xd.iloc[i], yd.iloc[i]
        # Sample of the Friday rows.
        j = np.sort(rng.choice(len(Xf), size=min(args.quick, len(Xf)), replace=False)); Xf, yf = Xf.iloc[j], yf.iloc[j]
    # Group masks as numpy arrays: two-way and one-way flows.
    two = (Xf[BWD] > 0).to_numpy(); one = ~two
    # Labels as a numpy array.
    yv = yf.to_numpy()

    # Conditions: (method, k, draw, feature list); first the full set.
    conds = [(s23.FULL_NAME, len(feats), 0, feats)]
    # The four selection methods at each requested size.
    for name, key in s23.METHODS.items():
        # Each size.
        for k in args.k:
            # Consensus top-k subset (JSON keys are strings).
            conds.append((name, k, 0, consensus[key][str(k)]))
    # The ten random subsets at each requested size.
    for k in args.k:
        # Each draw.
        for d in range(10):
            # Random subset from the saved file.
            conds.append(("Random subset", k, d, randoms[f"k{k}_draw{d}"]))

    # Output file; rows already saved are skipped on restart.
    out = config.EVALUATION_DIR / f"friday_ddos_two_way_runs{suffix}.csv"
    # Load the rows saved so far.
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    # Keys of the finished models.
    done = {(r["classifier"], r["method"], int(r["k"]), int(r["draw"]), int(r["seed"])) for r in rows}
    # Start time for progress messages.
    t0 = time.time()
    # Each classifier.
    for clf in classifiers:
        # Each condition.
        for method, k, d, cols in conds:
            # Each model seed.
            for seed in s23.SEEDS:
                # Skip models that are already saved.
                if (clf, method, k, d, seed) in done:
                    continue
                # Build and train the model on the selected columns of the development rows (as in script 23).
                model = s23.make_model(clf, seed, yd).fit(Xd[cols], yd)
                # Default decision rule: predict().
                pred = model.predict(Xf[cols])
                # Rates on the whole file, the two-way flows and the one-way flows.
                row = dict(classifier=clf, method=method, k=k, draw=d, seed=seed)
                # Whole file (compared with script 23 below).
                row.update({f"all_{a}": b for a, b in group_rates(yv, pred, np.ones(len(yv), bool)).items()})
                # Two-way flows.
                row.update({f"two_{a}": b for a, b in group_rates(yv, pred, two).items()})
                # One-way flows.
                row.update({f"one_{a}": b for a, b in group_rates(yv, pred, one).items()})
                # Keep the row and save the file after every model.
                rows.append(row); pd.DataFrame(rows).to_csv(out, index=False)
                # Progress message.
                print(f"{clf:13s} {method[:22]:22s} k={k:<3d} draw={d} seed={seed}  {time.time() - t0:7.0f}s", flush=True)

    # All runs as a table.
    runs = pd.DataFrame(rows)
    # Mean and standard deviation over seeds (and over draws for the random subsets, seed-averaged first).
    seedavg = runs.groupby(["classifier", "method", "k", "draw"])[["all_recall", "all_fpr", "two_recall", "two_fpr", "one_recall", "one_fpr"]].mean()
    # For methods the draw is 0; for random subsets the summary is the mean and range over the ten draws.
    summ = seedavg.groupby(["classifier", "method", "k"]).agg(["mean", "min", "max"]).mul(100).round(2)
    # Flatten the column names.
    summ.columns = ["_".join(c) for c in summ.columns]
    # Save the summary.
    summ.reset_index().to_csv(config.EVALUATION_DIR / f"friday_ddos_two_way_summary{suffix}.csv", index=False)

    # Check against script 23: the whole-file recall of the methods must equal the saved values (not in smoke tests).
    ref_path = config.EVALUATION_DIR / "v2_evaluation_runs.csv"
    # Only when the reference file exists and this is a full run.
    if ref_path.exists() and not args.quick:
        # Saved results of script 23 for the Friday DDoS file.
        ref = pd.read_csv(ref_path)
        # Keep Friday DDoS and the same method names.
        ref = ref[ref.dataset == FRIDAY].rename(columns={"recall": "ref_recall"})
        # Match each new run to the saved run with the same classifier, method, k and seed.
        mine = runs[runs.method != "Random subset"]
        # Merge on the identifying columns.
        m = mine.merge(ref[["classifier", "method", "k", "seed", "ref_recall"]], on=["classifier", "method", "k", "seed"])
        # Largest absolute difference in recall; zero means the models were reproduced exactly.
        print("models matched to script 23:", len(m), " largest recall difference:", float((m.all_recall - m.ref_recall).abs().max()))
    # Print the two-way summary for the notebook.
    print(summ[["two_recall_mean", "two_fpr_mean", "one_recall_mean", "all_recall_mean"]].to_string())


# Run main() when the script is started directly.
if __name__ == "__main__":
    main()
