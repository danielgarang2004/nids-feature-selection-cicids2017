"""Step 35b: compare the distribution of per-split subsets with random subsets of the same size.

Input  : outputs/evaluation/per_split_runs.csv   (script 35: 20 inner splits x 4 methods x 7 sizes x 2 classifiers x 4 data sets)
         outputs/evaluation/random_subset_baseline_runs.csv        (Random Forest, 10 random subsets, model seed 2026 used here)
         outputs/evaluation/v2_random_baseline_xgboost_runs.csv    (XGBoost, 10 random subsets, model seed 2026 used here)
Statistic: probability of superiority P(method subset > random subset) over all 20 x 10 pairs (ties count one half).
           Cliff's delta = 2P - 1 (0 = no difference). 95% interval by a percentile bootstrap that resamples the
           20 inner splits and the 10 random subsets separately (2,000 resamples, seed 2026).
Reading   : DESCRIPTIVE. The 20 inner splits overlap heavily and are not independent, so the interval is
           optimistic about the method side. A cell is called 'above random' only if the whole interval is
           above 0.5 for both classifiers on the same data set and size; this mirrors the two-classifier rule of script 27.
Output : outputs/evaluation/per_split_vs_random.csv  and  per_split_vs_random_counts.csv
"""
# pandas and numpy for the calculation
import numpy as np
# pandas for the tables
import pandas as pd
# project paths
import config

# the two measures compared
MEASURES = ["recall", "balanced_accuracy"]
# number of bootstrap resamples
B = 2000


def prob_superiority(a, b):
    """P(a > b) over all pairs, ties counted as one half."""
    # pairwise comparison matrix
    diff = a[:, None] - b[None, :]
    # greater counts 1, equal counts 0.5
    return ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size


def main():
    # random generator with the fixed seed
    rng = np.random.default_rng(2026)
    # per-split results of the four methods
    ps = pd.read_csv(config.EVALUATION_DIR / "per_split_runs.csv")
    # random-subset results, Random Forest (column rf_seed) and XGBoost (column seed), model seed 2026 only
    rf = pd.read_csv(config.EVALUATION_DIR / "random_subset_baseline_runs.csv").rename(columns={"rf_seed": "seed"})
    # label the Random Forest results
    rf["classifier"] = "Random Forest"
    # random-subset results of XGBoost
    xg = pd.read_csv(config.EVALUATION_DIR / "v2_random_baseline_xgboost_runs.csv")
    # stack the two classifiers
    rnd = pd.concat([rf, xg])
    # model seed 2026 only, to match the per-split models
    rnd = rnd[rnd.seed == 2026]
    # collect one row per cell
    rows = []
    # one cell = classifier, data set, method and size
    for (clf, ds, method, k), g in ps.groupby(["classifier", "dataset", "method", "k"]):
        # the random subsets of the same classifier, data set and size
        r = rnd[(rnd.classifier == clf) & (rnd.dataset == ds) & (rnd.k == k)]
        # random subsets were evaluated on Wednesday and Friday DDoS only; skip the other files
        if len(r) == 0:
            # skip data sets without random subsets
            continue
        # compare each measure separately
        for meas in MEASURES:
            # values of the 20 splits (a) and of the 10 random subsets (b)
            a = g[meas].to_numpy(float); b = r[meas].to_numpy(float)
            # probability that a method subset beats a random subset
            p = prob_superiority(a, b)
            # bootstrap: resample splits and random subsets separately
            bs = [prob_superiority(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(B)]
            # 95% percentile interval of the bootstrap
            lo, hi = np.percentile(bs, [2.5, 97.5])
            # store the cell's numbers (in percent) and its interval
            rows.append(dict(classifier=clf, dataset=ds, method=method, k=k, measure=meas,
                             n_method=len(a), n_random=len(b), method_mean=a.mean() * 100, method_sd=a.std(ddof=1) * 100,
                             random_mean=b.mean() * 100, random_sd=b.std(ddof=1) * 100,
                             p_superiority=p, ci_lo=lo, ci_hi=hi, cliffs_delta=2 * p - 1))
    # collect all cells in one table
    out = pd.DataFrame(rows)
    # cell label per classifier
    out["label"] = np.where(out.ci_lo > 0.5, "above", np.where(out.ci_hi < 0.5, "below", "unclear"))
    # save the cell-level table
    out.to_csv(config.EVALUATION_DIR / "per_split_vs_random.csv", index=False)
    # combine the two classifiers: 'above' only if both are above, 'below' only if both are below
    wide = out.pivot_table(index=["dataset", "method", "k", "measure"], columns="classifier", values="label", aggfunc="first").reset_index()
    # 'above' or 'below' only if both classifiers agree
    wide["both"] = np.where((wide["Random Forest"] == "above") & (wide["XGBoost"] == "above"), "above in both",
                    np.where((wide["Random Forest"] == "below") & (wide["XGBoost"] == "below"), "below in both", "unclear or disagree"))
    # count the cells per data set, measure and label
    counts = wide.groupby(["dataset", "measure", "both"]).size().unstack(fill_value=0).reset_index()
    # save the counts
    counts.to_csv(config.EVALUATION_DIR / "per_split_vs_random_counts.csv", index=False)
    # show the counts
    print(counts.to_string(index=False))


# run only when executed as a script
if __name__ == "__main__":
    # run the script
    main()
