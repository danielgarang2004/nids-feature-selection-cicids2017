NIDS RESEARCH PROTOTYPE  -  how to run it
=========================================

TO RUN (no internet, nothing to install):
  1. Keep these files together in one folder:
        index.html   models.js   models_xgb.js   samples.js   demo_upload_friday_ddos.csv
  2. Double-click index.html. It opens in Chrome, Edge, Firefox or Safari.
  3. Wait 2 to 3 seconds while it loads the trained models (about 40 MB).

TABS
  1  Demo                Guided walk through the results of the thesis, in five steps: stability of the selection,
                         the same day, another day, an attack family hidden from training, and the verdict.
                         Same-day and another-day steps run the real detectors live; the others show the saved thesis
                         results (each step says which). Keys: Right/Space = next, Left = back.
  2  Detect              Pick traffic, classifier (Random Forest or XGBoost), method, k (5,10,15,20,30,40,50),
                         a random subset, or all 66 features. Shows recall, false-positive rate, confusion matrix, flows.
  3  Live monitor        Replays the traffic flow by flow with alerts, caught and missed attacks.
  4  Compare             Runs the four methods, a random subset and all 66 features side by side (one size or all sizes).
  5  Results             Saved thesis results: stability charts (Experiment 1 and 2), results for every k and test day,
                         and every hidden attack family.
  6  How it works        Pipeline, numbers and limits.
  Big screen / Full screen buttons in the header help in a large room.

COVERAGE
  72 detectors: 2 classifiers x (4 methods x 7 sizes + 7 random subsets + all 66 features).

UPLOAD YOUR OWN FILE
  On Detect choose "Upload my own CICIDS2017 CSV file". The file needs the original column names.
  Example: demo_upload_friday_ddos.csv (3,000 Friday DDoS flows). Up to 50,000 flows are read.

REBUILD (only if you change the experiments): scripts/prototype_build/export_models.py writes models.js and
  models_xgb.js; samples.py writes the traffic samples; thesis_data.py writes the saved thesis results.

NOTES
  Random Forest: 50 trees, balanced class weights, depth limited to 14, at least 10 flows per leaf (keeps the file small).
  XGBoost: thesis settings (100 trees, depth 6, learning rate 0.3, subsample 0.8, colsample 0.8, scale_pos_weight).
  Both trained once (seed 2026) on the Wednesday development rows. A single model can differ from the 5-seed
  averages in the thesis, especially XGBoost on other days. Browser predictions were checked against Python
  for all 72 detectors on 4 samples (288 of 288 identical to within 1e-5).
  Experiment 2 is shown as saved results only. This is a research prototype, not a deployable system.
