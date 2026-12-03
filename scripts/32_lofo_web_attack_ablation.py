"""LOFO exploratory check (appendix): is the high web_attack recall of permutation importance due to one feature?

Decided after the final LOFO results (script 31) and labelled exploratory.  It reads the saved round
(outputs/lofo/web_attack) and retrains models on the SAME development rows; it changes nothing in the
main results.

Variants (hidden family = web_attack; models: Random Forest and XGBoost, model seeds MODEL_SEEDS):
  PI-10                    permutation-importance consensus subset, k = 10
  PI-10 minus <feature>    each of its 10 features removed in turn (leave-one-feature-out)
  PI-20, PI-20 minus Fwd IAT Min
  Full, Full minus Fwd IAT Min

Reading rule fixed BEFORE running: a feature "drives" the result if removing it lowers mean hidden recall by
more than 20 percentage points for BOTH classifiers (compared with the same subset without the removal).
Nothing else is concluded from this check.

Usage (project root):  python scripts/32_lofo_web_attack_ablation.py
Output: outputs/lofo/analysis/web_attack_ablation_runs.csv and web_attack_ablation_summary.csv/.md
Saves after every model; can be stopped and restarted.
"""
# importlib lets this script import a module whose file name starts with a number.
import importlib
# json reads the saved consensus subsets.
import json
# time measures run time for progress messages.
import time

# pandas for the results tables.
import pandas as pd

# Shared settings from config.py.
import config
# Shared LOFO settings and helpers.
import lofo_common as lc

# Import script 30 as a module (reuses its make_model and metrics so models and metrics are identical to the main run).
ev = importlib.import_module("30_lofo_evaluation")

# The hidden family examined in this exploratory check.
HIDDEN = "web_attack"
# The single feature whose removal is tested.
TARGET_FEATURE = "Fwd IAT Min"


# Runs the whole ablation check.
def main():
    # Folder with the main LOFO results.
    base = config.OUTPUT_DIR / "lofo"
    # Folder for the analysis outputs.
    out = base / "analysis"
    # Create it if missing.
    out.mkdir(parents=True, exist_ok=True)
    # File where every individual run of this check is saved.
    runs_file = out / "web_attack_ablation_runs.csv"

    # Load the cleaned data.
    data = lc.load_data()
    # Model feature names.
    features = lc.feature_columns(data)
    # Check that the tested feature really is a feature.
    assert TARGET_FEATURE in features, f"{TARGET_FEATURE} not among the features"
    # Load the saved web_attack round (the same development rows as the main run).
    fold, meta = lc.load_fold(base / HIDDEN)
    # Load that round's consensus subsets.
    consensus = json.loads((base / HIDDEN / "consensus_subsets.json").read_text())
    # Permutation-importance consensus subset at k = 10.
    pi10 = consensus["permutation_importance"]["10"]
    # Permutation-importance consensus subset at k = 20.
    pi20 = consensus["permutation_importance"]["20"]
    # Check that the tested feature is in both subsets, as the design expects.
    assert TARGET_FEATURE in pi10 and TARGET_FEATURE in pi20, "expected the feature in the PI-10 and PI-20 subsets"

    # Dictionary of feature-set variants to train; starts with PI-10.
    variants = {"PI-10": pi10}
    # Loop over the 10 features of PI-10.
    for f in pi10:
        # Add the PI-10 subset with this one feature removed (leave-one-feature-out).
        variants[f"PI-10 minus {f}"] = [c for c in pi10 if c != f]
    # Add the PI-20 subset.
    variants["PI-20"] = pi20
    # Add PI-20 without the tested feature.
    variants[f"PI-20 minus {TARGET_FEATURE}"] = [c for c in pi20 if c != TARGET_FEATURE]
    # Add the full feature set.
    variants["Full"] = features
    # Add the full feature set without the tested feature.
    variants[f"Full minus {TARGET_FEATURE}"] = [c for c in features if c != TARGET_FEATURE]

    # Development rows (benign plus seen families) used for training.
    dev = data.iloc[fold["dev"]]
    # Training features and binary labels.
    Xd, yd = dev[features], dev["target"].astype("int8")
    # Hidden-family flows (the positives).
    X_hid = data.iloc[fold["hidden"]][features]
    # Common benign test flows (the negatives).
    X_ben = data.iloc[fold["benign_test"]][features]

    # Reload earlier runs if the file exists, so a stopped run can resume.
    rows = pd.read_csv(runs_file).to_dict("records") if runs_file.exists() else []
    # Set of finished runs (variant, classifier, seed) to skip.
    done = {(r["variant"], r["classifier"], int(r["seed"])) for r in rows}
    # Total model fits: variants x 2 classifiers x model seeds.
    total = len(variants) * 2 * len(lc.MODEL_SEEDS)
    # Progress counter and start time.
    n, t0 = 0, time.time()
    # Loop over the two classifiers.
    for classifier in ["Random Forest", "XGBoost"]:
        # Loop over the variants.
        for name, cols in variants.items():
            # Loop over the model seeds.
            for seed in lc.MODEL_SEEDS:
                # Count this run.
                n += 1
                # If it was already done...
                if (name, classifier, seed) in done:
                    # ...skip it (resume).
                    continue
                # Train the model on the development rows using only this variant's features.
                model = ev.make_model(classifier, seed, yd).fit(Xd[cols], yd)
                # Predicted class and attack probability on the hidden-family flows.
                ph, sh = model.predict(X_hid[cols]).astype(int), model.predict_proba(X_hid[cols])[:, 1]
                # Predicted class and attack probability on the benign test flows.
                pb, sb = model.predict(X_ben[cols]).astype(int), model.predict_proba(X_ben[cols])[:, 1]
                # Compute the metrics (hidden family as positives, benign as negatives).
                r = ev.metrics(ph, sh, pb, sb)
                # Add identifying columns to the result row.
                r.update(variant=name, classifier=classifier, seed=seed, n_features=len(cols))
                # Add the row to the list.
                rows.append(r)
                # Save all results so far, so a stop loses at most one model.
                pd.DataFrame(rows).to_csv(runs_file, index=False)
                # Print progress and elapsed time.
                print(f"[{n}/{total}] {classifier} | {name} | seed {seed}: {time.time() - t0:.0f}s total", flush=True)

    # Table of all runs.
    runs = pd.DataFrame(rows)
    # Loop over the fractions to convert.
    for c in ["recall", "fpr", "balanced_accuracy"]:
        # Convert recall, false-alarm rate and balanced accuracy to percent.
        runs[c] = runs[c] * 100
    # Summary per classifier and variant (original order kept): number of features, mean and SD of recall, mean FPR and balanced accuracy.
    summ = (runs.groupby(["classifier", "variant"], sort=False)
            .agg(n_features=("n_features", "first"), recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
                 fpr_mean=("fpr", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean"))
            .reset_index())
    # change in mean recall against the subset without the removal
    # Variants without any removal; used as the reference.
    ref = {"PI-10": "PI-10", "PI-20": "PI-20", "Full": "Full"}
    # Finds which unmodified subset a variant belongs to.
    def parent(v):
        # Try each reference name.
        for p in ("PI-10", "PI-20", "Full"):
            # A variant belongs to it if it is that name or starts with "<name> minus ".
            if v == p or v.startswith(p + " minus "):
                # Return the reference name.
                return p
    # Mean recall of the unmodified subsets, indexed by classifier and variant.
    base_recall = summ[summ.variant.isin(ref)].set_index(["classifier", "variant"]).recall_mean
    # Add the parent subset name to each row.
    summ["parent"] = summ.variant.map(parent)
    # Change in mean recall (percentage points) of each variant compared with its parent subset, same classifier.
    summ["change_vs_parent_pts"] = [r.recall_mean - base_recall[(r.classifier, r.parent)] for r in summ.itertuples()]
    # Save the summary rounded to 3 decimals.
    summ.round(3).to_csv(out / "web_attack_ablation_summary.csv", index=False)
    # Save the summary as Markdown.
    (out / "web_attack_ablation_summary.md").write_text(lc.md_table(summ.round(2)), encoding="utf-8")
    # Print setting: allow wide tables.
    pd.set_option("display.width", 220, "display.max_rows", 200)
    # Print a heading.
    print("\nHidden-family recall, false-alarm rate (percent) and change against the subset without the removal:")
    # Print the key columns rounded to 2 decimals.
    print(summ[["classifier", "variant", "n_features", "recall_mean", "recall_sd", "fpr_mean",
                "balanced_accuracy_mean", "change_vs_parent_pts"]].round(2).to_string(index=False))
    # Table of the recall change for each removal, one column per classifier.
    drive = summ[summ.variant.str.contains(" minus ")].pivot_table(index="variant", columns="classifier",
                                                                   values="change_vs_parent_pts")
    # A feature "drives" the result if recall drops by more than 20 points in both classifiers (rule fixed before running).
    drive["drives_result"] = (drive < -20).all(axis=1)
    # Print a heading naming the pre-set rule.
    print("\nFeatures whose removal lowers recall by more than 20 points in BOTH classifiers (pre-set rule):")
    # Print the table.
    print(drive.round(2).to_string())
    # Print where the outputs were saved.
    print("Saved to", out)


# Run main() only when the file is executed directly.
if __name__ == "__main__":
    # Start the check.
    main()
