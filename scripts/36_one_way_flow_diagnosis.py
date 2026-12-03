"""Step 36: what are the one-way DDoS flows, and are they missed because of the decision threshold?

Script 16 showed that recall on Friday DDoS (about 63.5%) equals the share of attack flows with backward packets,
and that the one-way attack flows (36.3%) are almost never detected. This script adds three descriptive checks.
Nothing here changes an earlier result.

  1. Same-day control: how well does the full-feature Random Forest (trained on Wednesday development rows,
     seed 2026) detect ONE-WAY attack flows inside the Wednesday outer test set? (about 8.6% of Wednesday attack
     flows are one-way.) If it detects them, one-way flows are not undetectable in themselves.
  2. Profile: medians of key features for Friday one-way attack, Friday two-way attack, Friday one-way benign,
     Wednesday one-way attack and Wednesday one-way benign flows, so that the reader can see which group the
     Friday one-way attack flows resemble.
  3. Threshold: recall on Friday one-way attack flows and false-alarm rate on Friday benign flows when the
     attack probability is thresholded at 0.5, 0.4, 0.3, 0.2, 0.1 and 0.05 (the decision rule of the thesis is predict()).

Output: outputs/evaluation/one_way_flow_diagnosis.json, one_way_flow_profile.csv, one_way_flow_threshold.csv
"""
# json for the summary
import json
# numpy and pandas
import numpy as np
# pandas for the tables
import pandas as pd
# Random Forest as in the other scripts
from sklearn.ensemble import RandomForestClassifier
# project paths
import config
# loader from script 16 (parquet or csv.gz)
import importlib.util
# path handling
from pathlib import Path

# load script 16 for its loader function
_spec = importlib.util.spec_from_file_location("s16", Path(__file__).resolve().parent / "16_one_way_flow_check.py")
# load script 16 as a module to reuse its loader
s16 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s16)
# column that counts backward packets
BWD = s16.BWD
# features shown in the profile
PROFILE = ["Total Fwd Packets", "Total Backward Packets", "Flow Duration", "Total Length of Fwd Packets",
           "Fwd Packet Length Mean", "Flow IAT Mean", "Fwd IAT Min", "Init_Win_bytes_forward", "Init_Win_bytes_backward"]


def main():
    # Wednesday and its indices
    wed = s16.load(config.PROCESSED_DIR / "Wednesday_clean.parquet")
    # feature names (all columns except the target)
    feats = [c for c in wed.columns if c != "target"]
    # outer development rows (training)
    dev = np.load(config.SPLITS_DIR / "outer_development_indices.npy")
    # outer test rows (held-out Wednesday)
    tst = np.load(config.SPLITS_DIR / "outer_test_indices.npy")
    # training features and labels
    Xd, yd = wed[feats].iloc[dev], wed["target"].astype("int8").iloc[dev]
    # Wednesday test features and labels
    Xt, yt = wed[feats].iloc[tst], wed["target"].astype("int8").iloc[tst]
    # full-feature Random Forest, same settings as script 23
    model = RandomForestClassifier(n_estimators=config.RANDOM_FOREST_TREES, random_state=config.OUTER_TEST_SEED,
                                   n_jobs=-1, class_weight="balanced").fit(Xd, yd)
    # collect the summary numbers here
    out = {}
    # 1. same-day control on the Wednesday outer test set
    pred_t = model.predict(Xt)
    # attack flows of the Wednesday test set
    att = yt == 1
    # one-way flows: no backward packets
    ow = Xt[BWD] == 0
    # number of Wednesday test attack flows
    out["wed_test_attack_flows"] = int(att.sum())
    # number of one-way attack flows in the test set
    out["wed_test_one_way_attack_n"] = int((att & ow).sum())
    # recall on the one-way attack flows
    out["wed_test_recall_one_way_attack"] = float((pred_t[(att & ow).values] == 1).mean())
    # recall on the attack flows with replies
    out["wed_test_recall_with_replies_attack"] = float((pred_t[(att & ~ow).values] == 1).mean())
    # false-alarm rate on one-way benign flows
    out["wed_test_false_alarm_one_way_benign"] = float((pred_t[((~att) & ow).values] == 1).mean())
    # 2. and 3. Friday DDoS
    f = s16.load(config.PROCESSED_DIR / "friday_ddos_clean.parquet")
    # attack probability for every Friday flow
    proba = model.predict_proba(f[feats])[:, 1]
    # class predicted with the thesis decision rule predict()
    pred = model.predict(f[feats])
    # Friday attack flows
    fa = f.target == 1
    # Friday one-way flows
    fow = f[BWD] == 0
    # recall on all Friday DDoS attack flows
    out["fri_recall_all"] = float((pred[fa.values] == 1).mean())
    # recall on the one-way Friday attack flows
    out["fri_recall_one_way_attack"] = float((pred[(fa & fow).values] == 1).mean())
    # recall on the Friday attack flows with replies
    out["fri_recall_with_replies_attack"] = float((pred[(fa & ~fow).values] == 1).mean())
    # profile table
    groups = {
        "friday_attack_one_way": f[fa & fow], "friday_attack_with_replies": f[fa & ~fow],
        "friday_benign_one_way": f[~fa & fow], "wednesday_attack_one_way": wed[(wed.target == 1) & (wed[BWD] == 0)],
        "wednesday_benign_one_way": wed[(wed.target == 0) & (wed[BWD] == 0)]}
    # median feature values of each group
    prof = pd.DataFrame({g: d[PROFILE].median() for g, d in groups.items()})
    # add the number of flows per group
    prof.loc["n_flows"] = [len(d) for d in groups.values()]
    # save the profile table
    prof.to_csv(config.EVALUATION_DIR / "one_way_flow_profile.csv")
    # threshold table
    rows = []
    # thresholds on the attack probability (>= threshold counts as attack)
    for t in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
        # recall and false-alarm rate at this threshold
        rows.append(dict(threshold=t, recall_all=float((proba[fa.values] >= t).mean()),
                         recall_one_way_attack=float((proba[(fa & fow).values] >= t).mean()),
                         false_alarm_benign=float((proba[(~fa).values] >= t).mean())))
    # save the threshold table
    pd.DataFrame(rows).to_csv(config.EVALUATION_DIR / "one_way_flow_threshold.csv", index=False)
    # median attack probability of the one-way attack flows (how close to the cut-off are they?)
    out["fri_one_way_attack_median_proba"] = float(np.median(proba[(fa & fow).values]))
    # save the summary numbers
    (config.EVALUATION_DIR / "one_way_flow_diagnosis.json").write_text(json.dumps(out, indent=2))
    # show the results
    print(json.dumps(out, indent=2)); print(prof.to_string()); print(pd.DataFrame(rows).to_string(index=False))


# run only when executed as a script
if __name__ == "__main__":
    # run the script
    main()
