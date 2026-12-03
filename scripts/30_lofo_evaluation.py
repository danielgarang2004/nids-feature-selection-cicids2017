"""LOFO step 2: train on the seen families and test on the hidden family.

For every round (hidden family) the consensus subsets from script 29 (k in K_EVAL), random subsets of
the same sizes and the full feature set are used to train
  * Random Forest (50 trees, class_weight='balanced'), and
  * XGBoost (fixed, untuned: 100 trees, depth 6, lr 0.3, subsample 0.8, colsample 0.8, hist,
    scale_pos_weight = benign/attack in the training rows),
with model seeds MODEL_SEEDS.  No hyper-parameter, threshold or subset is chosen using the hidden family.
The class is model.predict(), as in every earlier script.

Evaluation sets (all share one common benign test set):
  hidden        hidden-family flows (positives) + common benign test (negatives)   <- primary
  seen_control  attack flows of the seen families from the test blocks + the same benign test
  seen_<family> the same, one seen family at a time

Runs are saved after every model, so the script can be stopped and restarted.

Usage (project root)
  python scripts/30_lofo_evaluation.py --pilot             timing only: first round, seed 2026, 1 draw (outputs/lofo_pilot)
  python scripts/30_lofo_evaluation.py                     everything
  python scripts/30_lofo_evaluation.py --classifiers rf    Random Forest only
  python scripts/30_lofo_evaluation.py --folds bot
  python scripts/30_lofo_evaluation.py --quick 20000       smoke test (outputs/lofo_quick)
"""
# argparse reads the command-line options.
import argparse
# json reads each round's consensus subsets.
import json
# time measures run time for progress messages.
import time
# Path is used for the optional --data file.
from pathlib import Path

# numpy for arrays, random draws and concatenation.
import numpy as np
# pandas for the results table.
import pandas as pd
# Random Forest classifier.
from sklearn.ensemble import RandomForestClassifier
# ROC-AUC metric.
from sklearn.metrics import roc_auc_score

# Shared settings from config.py.
import config
# Shared LOFO settings and helpers.
import lofo_common as lc

# Command-line short names mapped to the two classifier names used in the results.
CLASSIFIERS = {"rf": "Random Forest", "xgb": "XGBoost"}


# Builds an unfitted model for one classifier, seed and training label set.
def make_model(classifier, seed, y_train):
    # Random Forest branch.
    if classifier == "Random Forest":
        # Forest with the configured number of trees (50), seeded, all cores, and class_weight balanced.
        return RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=seed,
                                      n_jobs=-1, class_weight="balanced")
    # XGBoost is imported only when needed, so a Random-Forest-only run does not need it installed.
    from xgboost import XGBClassifier
    # Counts of benign (negative) and attack (positive) rows in the training labels.
    n_neg, n_pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    # Fixed, untuned XGBoost settings; scale_pos_weight = benign/attack in the training rows (about 1 because training is 1:1) and the seed is passed in.
    return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, subsample=0.8, colsample_bytree=0.8,
                         tree_method="hist", scale_pos_weight=n_neg / n_pos, random_state=seed,
                         n_jobs=-1, eval_metric="logloss")


# Computes the result metrics for one evaluation set: attack flows (positives) against the common benign test (negatives).
def metrics(pred_pos, score_pos, pred_neg, score_neg):
    # Counts of attack flows detected (TP) and missed (FN) from the 0/1 predictions.
    tp, fn = int(pred_pos.sum()), int((1 - pred_pos).sum())
    # Counts of benign flows wrongly flagged (FP) and correctly passed (TN).
    fp, tn = int(pred_neg.sum()), int((1 - pred_neg).sum())
    # Recall (detection rate) = TP / all attack flows; NaN if there are none.
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    # Specificity = TN / all benign flows; NaN if there are none.
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    # Precision = TP / flagged flows; 0 if nothing was flagged.
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    # F1 score written with the counts; 0 if the denominator is zero.
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    # ROC-AUC needs both classes, so guard against errors.
    try:
        # ROC-AUC from true labels (1 for attack scores, 0 for benign scores) and the predicted attack probabilities.
        auc = float(roc_auc_score(np.r_[np.ones(len(score_pos)), np.zeros(len(score_neg))],
                                  np.r_[score_pos, score_neg]))
    # This happens when AUC cannot be computed (e.g. one class missing).
    except ValueError:
        # Report NaN in that case.
        auc = float("nan")
    # Return all metrics in one dictionary: false alarm rate is 1 - specificity, balanced accuracy is the mean of recall and specificity.
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, positives=tp + fn, negatives=tn + fp, recall=rec, fpr=1 - spec,
                balanced_accuracy=(rec + spec) / 2, precision=prec, f1=f1, roc_auc=auc)


# Draws a random feature subset for a given hidden family, size k and draw number.
def random_subset(features, hidden, k, draw):
    # Generator seeded from a base plus the family's position, k and draw, so each random subset is reproducible and different.
    rng = np.random.default_rng(lc.RANDOM_SEED_BASE + 1000 * lc.FAMILIES.index(hidden) + 10 * k + draw)
    # Choose k features without repeats and return them sorted.
    return sorted(rng.choice(features, size=k, replace=False).tolist())


# Runs all evaluations for step 2 of LOFO.
def main():
    # Command-line parser.
    ap = argparse.ArgumentParser()
    # Option: which hidden families to run.
    ap.add_argument("--folds", nargs="*", default=None)
    # Option: which classifiers to run (default both).
    ap.add_argument("--classifiers", nargs="*", choices=list(CLASSIFIERS), default=list(CLASSIFIERS))
    # Option: pilot run for timing only.
    ap.add_argument("--pilot", action="store_true")
    # Option: smoke test with this many rows per evaluation set.
    ap.add_argument("--quick", type=int, default=None)
    # Option: alternative data file.
    ap.add_argument("--data", default=None)
    # Read the options.
    args = ap.parse_args()
    # Full classifier names for the chosen short names.
    classifiers = [CLASSIFIERS[c] for c in args.classifiers]
    # Output folder: lofo_pilot, lofo_quick or lofo.
    base = config.OUTPUT_DIR / ("lofo_pilot" if args.pilot else "lofo_quick" if args.quick else "lofo")
    # Pilot uses only the first model seed.
    seeds = lc.MODEL_SEEDS[:1] if args.pilot else lc.MODEL_SEEDS
    # Pilot uses one random draw; otherwise the configured number (10).
    n_draws = 1 if args.pilot else lc.RANDOM_DRAWS

    # Load the cleaned data (or the alternative file).
    data = lc.load_data(Path(args.data) if args.data else None)
    # Model feature names.
    features = lc.feature_columns(data)
    # Rounds to run: those requested, or those with a consensus file from script 29.
    hidden_list = args.folds or [f for f in lc.FAMILIES if (base / f / "consensus_subsets.json").exists()]
    # In pilot mode...
    if args.pilot:
        # ...use only the first round.
        hidden_list = hidden_list[:1]
    # If no round is available...
    if not hidden_list:
        # ...stop and tell the user to run script 29 first.
        raise SystemExit("No round found. Run 29_lofo_selection.py first.")
    # File where all individual runs are saved.
    out_runs = base / "lofo_evaluation_runs.csv"
    # Reload earlier runs if the file exists, so a stopped run can resume.
    rows = pd.read_csv(out_runs).to_dict("records") if out_runs.exists() else []
    # Set of runs already finished (round, classifier, method, k, draw, seed) to skip.
    finished = {(r["hidden_family"], r["classifier"], r["method"], int(r["k"]), int(r["draw"]), int(r["seed"]))
                for r in rows}
    # Start time for progress messages.
    t0 = time.time()
    # Counter of runs handled so far.
    n_done = 0

    # One round per hidden family.
    for hidden in hidden_list:
        # Load this round's saved row positions and summary.
        fold, meta = lc.load_fold(base / hidden)
        # Load this round's consensus feature subsets.
        consensus = json.loads((base / hidden / "consensus_subsets.json").read_text())
        # Development (training) rows: benign plus seen families only.
        dev = data.iloc[fold["dev"]]
        # Training features and binary labels.
        Xd, yd = dev[features], dev["target"].astype("int8")
        # Evaluation sets: the common benign test flows and the hidden-family flows.
        sets = {"benign": data.iloc[fold["benign_test"]][features], "hidden": data.iloc[fold["hidden"]][features]}
        # Add each seen family's test flows (from test blocks) as a control.
        for f, idx in fold["seen_test"].items():
            # Store them under seen_<family>.
            sets[f"seen_{f}"] = data.iloc[idx][features]
        # Quick mode shrinks the evaluation sets.
        if args.quick:   # keep the smoke test small
            # Generator with fixed seed 1.
            rng = np.random.default_rng(1)
            # Keep a random sample of each evaluation set.
            sets = {k: v.iloc[np.sort(rng.choice(len(v), size=min(args.quick, len(v)), replace=False))]
                    for k, v in sets.items()}

        # Conditions to run: the full-feature baseline first (name, k, draw, feature list).
        conditions = [(lc.FULL_NAME, len(features), 0, features)]
        # Loop over the four selection methods.
        for name, key in lc.METHODS.items():
            # Loop over the subset sizes.
            for k in lc.K_EVAL:
                # Add the method's consensus subset of that size.
                conditions.append((name, k, 0, consensus[key][str(k)]))
        # Random-subset baseline: loop over sizes.
        for k in lc.K_EVAL:
            # Loop over the random draws.
            for d in range(n_draws):
                # Add a random subset of that size and draw.
                conditions.append(("Random subset", k, d, random_subset(features, hidden, k, d)))

        # Total number of model fits in this round (classifiers x conditions x model seeds).
        total = len(classifiers) * len(conditions) * len(seeds)
        # Reset the progress counter for this round.
        n_done = 0
        # Loop over the classifiers.
        for classifier in classifiers:
            # Loop over every condition.
            for method, k, draw, cols in conditions:
                # Model seeds to use.
                model_seeds = seeds
                # Loop over the model seeds.
                for seed in model_seeds:
                    # Count this run.
                    n_done += 1
                    # Key identifying this run.
                    key = (hidden, classifier, method, int(k), int(draw), int(seed))
                    # If it was already finished...
                    if key in finished:
                        # ...skip it (resume).
                        continue
                    # Start time of this model.
                    ts = time.time()
                    # Train the model on the training rows using only the chosen features.
                    model = make_model(classifier, seed, yd).fit(Xd[cols], yd)
                    # Dictionaries for predicted classes and attack probabilities per evaluation set.
                    pred, score = {}, {}
                    # Loop over the evaluation sets.
                    for name, X in sets.items():
                        # Predicted class (0/1) with model.predict, using the chosen features.
                        pred[name] = model.predict(X[cols]).astype(int)
                        # Predicted probability of the attack class.
                        score[name] = model.predict_proba(X[cols])[:, 1]
                    # Names of the seen-family test sets.
                    seen_names = [n for n in sets if n.startswith("seen_")]
                    # Hidden-family evaluation entry: predictions and scores.
                    evals = {"hidden": (pred["hidden"], score["hidden"])}
                    # If there are seen families...
                    if seen_names:
                        # ...build the seen_control entry by joining all seen-family predictions.
                        evals["seen_control"] = (np.concatenate([pred[n] for n in seen_names]),
                                                 # (continued) the matching scores are joined the same way.
                                                 np.concatenate([score[n] for n in seen_names]))
                        # Also add each seen family on its own.
                        for n in seen_names:
                            # Store its predictions and scores.
                            evals[n] = (pred[n], score[n])
                    # Loop over each evaluation set (hidden, seen_control and each seen family).
                    for ename, (pp, sp) in evals.items():
                        # Metrics: this set's attack flows against the common benign test set.
                        r = metrics(pp, sp, pred["benign"], score["benign"])
                        # Add identifying columns to the result row.
                        r.update(hidden_family=hidden, eval_set=ename, classifier=classifier, method=method,
                                 k=int(k), draw=int(draw), seed=int(seed), n_features=len(cols))
                        # Add the result row to the list.
                        rows.append(r)
                    # Make sure the output folder exists.
                    out_runs.parent.mkdir(parents=True, exist_ok=True)
                    # Save all results so far, so a stop loses at most one model.
                    pd.DataFrame(rows).to_csv(out_runs, index=False)
                    # Print progress and timing.
                    print(f"[{hidden} {n_done}/{total}] {classifier} | {method} k={k} draw={draw} seed={seed}: "
                          f"{time.time() - ts:.0f}s (total {(time.time() - t0) / 60:.1f} min)", flush=True)
    # Confirm where the results were saved.
    print("Saved", out_runs)
    # In pilot mode...
    if args.pilot:
        # ...remind that the numbers must not be read.
        print("PILOT: timing and code check only. Do not read the hidden-family numbers; "
              "the design is frozen from the timings, not from the results.")


# Run main() only when the file is executed directly.
if __name__ == "__main__":
    # Start the evaluation.
    main()
