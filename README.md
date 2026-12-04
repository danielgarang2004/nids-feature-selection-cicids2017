# Investigating Feature Selection for Machine Learning-Based Network Intrusion Detection: Stability and Detection under Changed Conditions on CICIDS2017

Code, saved results and an offline demo for the undergraduate thesis of **Daniel Garang Nyok Garang** (Bachelor of Smart Computing, Department of Smart Computing, Kyungdong University Global, 2026). Supervisor: Dr. Villa Munoz Romulo Nayrod.

## What the study asks

Feature selection is used to make network intrusion detectors cheaper, but a selected subset is usually judged on a test set from the same data collection. Two things are rarely checked: whether the same features would be chosen again from a different training sample, and whether the reduced detector still works when the collection day or the attack family changes. This study measures both on CICIDS2017.

| | Research question |
|---|---|
| **RQ1 (stability)** | How stable are the features chosen by each feature-selection method when the training sample changes? |
| **RQ2 (detection)** | Do consensus feature subsets detect attacks better than random subsets of the same size, and does the answer hold when conditions change? |

RQ2 is answered in three parts: **(a)** on the Wednesday test set, where conditions are the same as in training; **(b)** on three Friday files, where the collection day changes; and **(c)** on a hidden attack family, where the family changes and the data collection does not. Every subset is also compared with the full 66-feature set. A *consensus subset* is the set of features chosen most often across 20 repeated selection runs for a given method and size.

## Objectives

1. Measure the stability of the features chosen by four methods across 20 repeated training samples and seven subset sizes (5 to 50 features), using selection frequency, Jaccard similarity and Kuncheva's index.
2. Compare one consensus subset per method and size with 10 random subsets of the same size and with the full feature set, for a Random Forest and an XGBoost classifier, on the Wednesday test set and on three Friday files, using recall, false-positive rate and balanced accuracy.
3. Repeat the comparison with each of five attack families (flooding, portscan, bot, patator, web attack) hidden in turn from selection and training, and report the recall on the hidden family together with the false-positive rate.
4. Describe, as clearly labelled exploratory analyses, whether methods that differ in stability also differ in performance, which features account for the largest hidden-family effect, how much the selection varies between training samples, and what the one-way flows of Friday DDoS are.

## Design in brief

- **Data:** CICIDS2017 (MachineLearningCSV files), cleaned to 66 features. Binary task: benign or attack. Destination Port is excluded.
- **Selection methods:** mutual information, permutation importance, Gini importance, recursive feature elimination with a Random Forest (RFE-RF).
- **Classifiers:** Random Forest and XGBoost (untuned, thesis settings); five model seeds.
- **Experiment 1 (changed day):** features selected from Wednesday traffic in 20 repeated training samples (seeds 42–61); consensus subsets for k = 5, 10, 15, 20, 30, 40, 50 are tested on the Wednesday test set and on each Friday file separately (never pooled).
- **Experiment 2 (hidden family):** leave-one-attack-family-out. Each of five families is excluded from selection and training and used only for testing, with seen-family control tests.
- **Baselines:** the full 66-feature set and 10 random subsets of every size.
- **Variation reported:** over model seeds and fixed splits only. No significance tests across independent datasets are claimed.

## Main findings

These are the thesis results in short form; the thesis gives the numbers, tables and limits.

- **RQ1:** **Mutual information was the most stable method and permutation importance the least.** Mutual information gave almost the same subset in every training sample, RFE and Gini importance were moderately stable, and the stability of permutation importance fell as the subset grew. At 20 features in experiment 1 the mean Jaccard similarity was 0.99 for mutual information, 0.82 for RFE, 0.67 for Gini importance and 0.42 for permutation importance. The same order appeared in both experiments, so it is more likely a property of the methods than of one sample. Stability did not predict detection: across the 28 method-by-size cells of experiment 1, the Spearman correlation of stability with balanced accuracy was −0.28 on the Wednesday test set and +0.30 on Friday DDoS, with no consistent link.
- **RQ2(a), same conditions:** From 20 features, all four methods, the full set and most random subsets scored alike on the Wednesday test set. Selection added little.
- **RQ2(b), changed day:** On Friday DDoS traffic, recall was limited to about two thirds of attack flows, because one-way flows (36%) were rarely detected. In an exploratory split without them, three methods reached about 99%, like the best random subsets, but tuning changed this.
- **RQ2(c), hidden family:** Recall was near zero for portscan, bot and patator and low for flooding. The one large gain, for web attack, depended on a single feature (Fwd IAT Min); this is exploratory.
- **Overall:** Consensus subsets were not consistently better than random subsets when the day or the attack family changed, and no single method can be recommended. Selected subsets should be reported with random-subset and full-set baselines, with the false-positive rate beside every recall, and tested on another day and on a hidden family.

## Offline demo

`prototype/index.html` is a browser app that runs entirely offline (no server, no internet). Open the file in a modern browser. It contains 72 trained detectors (Random Forest and XGBoost, four methods, seven subset sizes, plus full-set and random-subset models) and the saved thesis results. The **Demo** tab walks through five steps: stability, same day, another day, a hidden attack family and the verdict. Steps marked *live run* are computed in the browser; steps marked *saved thesis result* show the stored thesis numbers. The other tabs let you run the detectors on sample traffic or on an uploaded CICIDS2017 CSV, replay traffic in a live monitor, compare feature sets, and browse all results. It is a research demonstration, not a deployable intrusion detection system. See `prototype/README.txt` and the screenshots in `prototype/screenshots/`.

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/` | The numbered Python scripts of the study (data cleaning, selection, stability, evaluation, hidden-family experiment, figures and tables) |
| `notebooks/` | Notebooks that run the scripts by phase |
| `outputs/` | Saved results: rankings, stability, evaluation, hidden-family tables, consensus subsets, figures |
| `prototype/` | The offline demo |
| `Thesis_Final/source/` | Figure scripts and figure files used in the thesis |
| `data/` | Where to place the dataset (see `data/README.md`); the data are not included |
| `docs/` | `PIPELINE_AND_RUN_ORDER.md`: the full run order and what each script does |
| `FIGURES.md` | Index of thesis figures and tables and the scripts that make them |

## Reproducing the results

1. Clone the repository and create a Python environment: `pip install -r requirements.txt`. Versions in the file are those used for the thesis.
2. Download CICIDS2017 (see below) and place the files as described in `data/README.md`.
3. Follow `docs/PIPELINE_AND_RUN_ORDER.md`. In short: `01_clean_data.py` → `02`, `21` (rankings) → `22` (stability and consensus subsets) → `23`, `24` (evaluation) → `28`–`31` (hidden-family experiment) → figure and table scripts.

The raw data (about 1.1 GB) and the cleaned data (about 450 MB) are not stored here. Long runs save after every model and can be restarted. All paths are relative to the project root.

## Data

CICIDS2017 was created by the Canadian Institute for Cybersecurity, University of New Brunswick: <https://www.unb.ca/cic/datasets/ids-2017.html>. This repository contains no copy of the dataset. Please follow the dataset's own terms of use.

Sharafaldin, I., Lashkari, A. H., and Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. *Proceedings of ICISSP*, 108–116.

## How to cite

Use the "Cite this repository" button on GitHub (from `CITATION.cff`), or cite the thesis: Garang Nyok Garang, D. (2026). *Investigating Feature Selection for Machine Learning-Based Network Intrusion Detection: Stability and Detection under Changed Conditions on CICIDS2017*. Bachelor of Smart Computing thesis, Kyungdong University Global.

## Licence

The code is released under the MIT licence (see `LICENSE`). The dataset is not part of this licence.
