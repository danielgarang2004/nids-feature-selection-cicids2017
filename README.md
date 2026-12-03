# Feature Selection for Machine-Learning-Based Network Intrusion Detection

**Stability and detection under changed conditions on CICIDS2017**

Final-year research project, Bachelor of Smart Computing, Department of Smart Computing, Kyungdong University Global (2026).
Author: Daniel Garang Nyok Garang.

**Contents:** [What it studies](#what-the-project-studies) · [Findings](#main-findings) · [Layout](#repository-layout) · [Quick start](#quick-start) · [Demo](#offline-demo-prototype) · [Reproducibility](#reproducibility-notes) · [Limits](#limits) · [Cite](#how-to-cite)

This repository holds the code, saved results and figure scripts of the thesis, plus an offline demonstration app.

## What the project studies

Four feature-selection methods (mutual information, permutation importance, Gini importance, and recursive feature elimination with a Random Forest) are compared on CICIDS2017 using two classifiers (Random Forest and XGBoost):

1. **Stability.** Does a method choose the same features when the training sample changes? Measured with the Kuncheva index over 20 repeated training samples, for subset sizes k = 5, 10, 15, 20, 30, 40, 50.
2. **Detection under changed conditions.** Are the selected subsets better than random subsets of the same size when the day (Wednesday to Friday) or the attack family (leave-one-attack-family-out) changes?

### Main findings
- Stability differs strongly between methods. At k = 20 the mean Kuncheva index is 0.99 for mutual information, 0.86 for RFE, 0.72 for Gini importance and 0.39 for permutation importance.
- Selected subsets were not consistently better than random subsets of the same size when the day or the attack family changed, so no single method can be recommended from these results.
- Friday DDoS recall stays near 63.5% for many subsets; about 36% of those flows have no backward packets (a hypothesis from the flow statistics; packet captures were not examined).

Full details, limits and tables are in the thesis.

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/` | Numbered experiment scripts (run order in `docs/PIPELINE_AND_RUN_ORDER.md`), shared `config.py` and `lofo_common.py` |
| `notebooks/` | Notebooks that call the scripts in order, with saved outputs |
| `outputs/` | Saved results (CSV and JSON): rankings, splits, stability, evaluation, leave-one-family-out, consensus tables |
| `Thesis_Final/source/` | The seven thesis figures (`figs/`) and the `make_fig_*.py` scripts that redraw them from `outputs/` |
| `prototype/` | Offline browser demo of the pipeline (open `prototype/index.html`) |
| `data/` | Where to put CICIDS2017 (see `data/README.md`) |
| `FIGURES.md` | Which script and result file produces each figure and table |

## Quick start

```bash
pip install -r requirements.txt
# redraw a thesis figure from the saved results (no model is re-run)
cd Thesis_Final/source
python make_fig_stability.py ../../figs_check
```

To rerun the experiments, download CICIDS2017 (`data/README.md`) and follow `docs/PIPELINE_AND_RUN_ORDER.md`. Some scripts fit hundreds of models and take hours.

## Offline demo (prototype)

`prototype/index.html` runs in any browser with no installation or internet. It contains 72 trained detectors (Random Forest and XGBoost; the four selection methods at k = 5, 10, 15, 20, 30, 40, 50; random subsets of each size; and all 66 features).

- **Demo:** a five-step walk through the thesis results: stability of the selection, the same day, another day, an attack family hidden from training, and the verdict. Same day and another day run the real detectors live; the other steps show the saved thesis results.
- **Detect, Live monitor, Compare:** choose traffic, classifier, method and k, or upload your own CICIDS2017 CSV.
- **Results:** the saved stability and detection results of both experiments for every subset size.

Browser predictions were checked against Python for all 72 detectors (288 of 288 matches). It is a research demonstration, not a deployable intrusion detection system.

![Another day](prototype/screenshots/3_demo_another_day.png)
![Verdict](prototype/screenshots/5_demo_verdict.png)

## Reproducibility notes
- Seeds: inner splits 42 to 61, outer split and final models 2026 to 2030.
- Versions used for the thesis are in `requirements.txt`. The seven figures were drawn with matplotlib 3.11.2; other versions differ by a few pixels in layout, not in data.
- The thesis tables were typed from the saved result files in `outputs/`.

## Limits
- One dataset (CICIDS2017), binary detection (BENIGN or ATTACK), and untuned classifiers in the main experiments, so the results show what happens under these conditions, not for every network.
- Development used Wednesday traffic only; other days and attack families test whether choices carry over.
- CICIDS2017 has known labelling and flow-construction problems in the literature; this work does not correct the dataset and measures the effect of duplicate records instead.
- The prototype is a demonstration, not a deployable system.

## How to cite
If you use the code or the saved results, please cite the thesis (see `CITATION.cff`):
> Garang, D. G. N. (2026). *Investigating Feature Selection for Machine Learning-Based Network Intrusion Detection: Stability and Detection under Changed Conditions on CICIDS2017.* Undergraduate thesis, Kyungdong University Global.

## Data and licence
The dataset is **not included** (about 1.1 GB). Download CICIDS2017 (MachineLearningCSV.zip) from the Canadian Institute for Cybersecurity: [https://www.unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html), and see `data/README.md` for where to put the files. Cite the dataset paper given there. The code in this repository is released under the MIT licence (`LICENSE`).
