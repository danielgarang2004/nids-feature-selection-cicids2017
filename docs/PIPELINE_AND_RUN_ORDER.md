# Feature-selection stability and cross-day generalisation in NIDS (CICIDS2017)

Design v2 (frozen): develop on Wednesday traffic; four selection methods (mutual information, permutation importance, Gini importance, RFE with a Random Forest; 20 inner splits with seeds 42-61, fixed Wednesday test set, seed 2026; consensus subsets for k = 5-50); two classifiers (Random Forest, untuned XGBoost; final models with seeds 2026-2030); evaluate on the Wednesday test set and on each Friday file separately (never pooled). Decision rule: model.predict(). Destination Port is excluded. See FIGURES.md for the figure and table index.

## Run order (from the project root, inside the Python environment)
1. `python scripts/01_clean_data.py --include-friday` -> `data/processed/`, `outputs/audit/`
2. `python scripts/02_run_20_seeds.py` -> `outputs/rankings/`, `outputs/splits/`
3. `python scripts/03_stability_and_consensus.py`, then `12_stability_by_k.py`
4. `python scripts/04_evaluate_consensus_models.py`, `13_performance_by_k.py`
5. Robustness and analysis: `09`, `10`, `12`, `16`, `17`, `18`, `11`, `19`
   Baseline and AUC (added after the first evaluation): `19_random_subset_baseline.py`, `20_roc_auc_by_k.py` (about 350 and 75 model fits; both save after every model and can be restarted; run them from notebook 04, Steps 7 and 8)
   Extended design v2 (added after the first results; run from notebook 05): `21_gini_rfe_rankings.py` (Gini and RFE rankings, 13 forest fits per seed), `22_stability_and_consensus_4methods.py` (stability and consensus subsets for four methods, seconds), `23_evaluate_4methods_2classifiers.py` (290 fits: Random Forest and XGBoost), `24_random_baseline_xgboost_and_comparison.py` (350 XGBoost fits and the comparison), `25_v2_figures_and_tables.py` (figures and tables from the saved results, seconds). `27_reading_rule_check.py` (applies the reading rule to the saved results, seconds). Needs `pip install xgboost`. Scripts 21, 23 and 24 save after every model and can be restarted.
6. The thesis figures are in `Thesis_Final/source/figs/`, drawn by the `make_fig_*.py` scripts in `Thesis_Final/source/`; the result tables come from scripts 22, 25, 31, 33 and 34; see `FIGURES.md`. Scripts 12, 13 and 15 still write the older two-method figures and tables (performance_by_k, stability_by_k, etc.); do not use those in the thesis. Script numbers 05, 06, 08 and 26 are not present (retired scripts were removed).

The seed-42 pilot script was removed; it was never part of the thesis.
Later exploratory and audit scripts (run from notebook 07 unless noted): `35_per_split_subset_evaluation.py` and `35b_per_split_analysis.py` (scores of the subset chosen in each of the 20 splits, to check the consensus step), `36_one_way_flow_diagnosis.py` (Friday DDoS flows with no backward packets), `39_tuning_check.py` (both classifiers tuned on Wednesday development rows only) and `40_training_prediction_time.py` (training and prediction time by subset size). Older scripts kept for the audit trail: `07` and `11` (Destination Port sensitivity), `14` (missed Friday DDoS flows), `15` (older two-method figures), `09` and `18` (why permutation-importance selection is unstable), `10` (duplicate-leakage check), `16` (one-way-flow check) and `17` (shortcut-feature ablation; run from notebooks 03 and 04).

Prototype (demonstration app): the `prototype/` folder is an offline browser app with a guided demo, 72 trained detectors and the saved thesis results (open `prototype/index.html`; see `prototype/README.txt`). `scripts/prototype_build/export_models.py` trains and exports the detectors, `samples.py` writes the traffic samples and `thesis_data.py` writes the saved results shown in the Results tab. Run them from the project root; they need the processed Wednesday data.
Notebooks in `notebooks/` call the scripts in the same order.

## Layout
See the top-level README for the repository layout.

Raw data: CICIDS2017 MachineLearningCSV files from the Canadian Institute for Cybersecurity.

## Experiment 2: leave-one-attack-family-out (LOFO)
Run from the project root (or notebook `06_lofo_experiment.ipynb`): `28_clean_all_days_with_families.py` -> `29_lofo_selection.py` (`--pilot` for a timing check) -> `30_lofo_evaluation.py` -> `31_lofo_analysis.py` (tables) -> `32_lofo_web_attack_ablation.py` (exploratory: web_attack without `Fwd IAT Min`) and `37_random_subsets_fwd_iat_min.py` (exploratory, no model: which random subsets contain `Fwd IAT Min`, run from notebook 07) and `38_friday_ddos_two_way_split.py` (exploratory: Friday DDoS recall for flows with and without backward packets; retrains 290 models, notebook 07 Step 6) -> `33_lofo_figures.py` (Figures 1-3, appendix figure, main table) -> `34_consensus_tables.py` (consensus feature tables for experiments 1 and 2, in `outputs/tables_consensus/`). Scripts 29 and 30 save as they go and can be restarted. Settings are in `scripts/lofo_common.py`; training is 1:1 benign:attack per round (`BALANCE_TRAINING`). Results go to `outputs/lofo/` (analysis tables in `analysis/`, figures in `figures/`).

## Moving to another computer
1. Copy the whole project folder (or clone it, then copy `data/` separately: `data/raw` is 1.1 GB and `data/processed` about 450 MB, so they are not in git).
2. Create a Python environment and `pip install -r requirements.txt`. Use the same versions as the thesis for identical numbers.
3. All paths are relative to the project root, so nothing needs editing. If `data/processed/all_days_family_clean.parquet` is missing, run script 28 (needs `data/raw`).
4. Long runs: use a terminal (`caffeinate -i python scripts/29_lofo_selection.py` on macOS) rather than a notebook.

