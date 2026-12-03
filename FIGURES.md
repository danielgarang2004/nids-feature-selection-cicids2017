# Figure and table index

## Figures in the thesis (7)
The seven thesis figures are in `Thesis_Final/source/figs/`. Every figure has a script in `Thesis_Final/source/` that redraws it from the saved result files in `outputs/` (no model is re-run). Run one with `python make_fig_<name>.py [output_folder]` from inside `Thesis_Final/source` (all six scripts take an optional output folder, which is created if missing). Without an argument it overwrites the files in `figs/`, so give a folder name to compare first.

**Reproduction and clarity (15 Oct 2026).** All seven figures are drawn by these scripts (Matplotlib, from the saved result files; `fig_pipeline` is a drawn diagram with no data). Before the clarity update, the scripts for `fig_stability`, `fig_wednesday`, `fig_flooding_fpr` and `fig_ablation` re-drew the thesis figures identically, pixel for pixel; this confirmed that those figures came from these scripts and the saved data. The original plotting code for `fig_friday_ddos`, `fig_hidden_family` and `fig_pipeline` had not been saved, so their scripts were written on 15 Oct 2026. All seven scripts were then edited to make the figures easier to read at the printed size (15 cm wide): larger axis labels, tick labels and legends (about 9 pt or more when printed), thicker lines and larger markers. The thesis was rebuilt with these versions and its page count did not change. The data plotted are unchanged. Fonts: the figures use Times New Roman or Liberation Serif, so a different computer may differ by a few pixels.

**Check of 15 Oct 2026.** The seven thesis figures were drawn with Matplotlib 3.11.2 and Liberation Serif. Re-running the six scripts with that version redraws all seven figures pixel for pixel (checked against the images inside the thesis). With Matplotlib 3.10 the layout differs by a few pixels, and in `fig_flooding_fpr` the top of the y-axis label can be cut off. To reproduce the thesis figures exactly, use `pip install matplotlib==3.11.2`; the plotted data are the same in either version.

| File | Where in the thesis | Built from |
|---|---|---|
| fig_pipeline.png | Chapter 4: experimental pipeline | make_fig_pipeline.py (drawn diagram, no data) |
| fig_stability.png | Chapter 5: stability of the four methods | outputs/lofo/analysis/lofo_stability_summary.csv (make_fig_stability.py) |
| fig_friday_ddos.png | Chapter 5: Friday DDoS detection | outputs/evaluation/ (make_fig_friday_ddos.py) |
| fig_hidden_family.png | Chapter 5: hidden-family recall | outputs/lofo/lofo_evaluation_runs.csv (make_fig_hidden_family.py) |
| fig_wednesday.png | Appendix: Wednesday results | outputs/evaluation/ (make_fig_wednesday.py) |
| fig_flooding_fpr.png | Appendix: flooding recall and false-positive rate | outputs/lofo/ (make_fig_appendix_e.py, also draws fig_ablation) |
| fig_ablation.png | Appendix: web_attack ablation (exploratory) | outputs/lofo/analysis/web_attack_ablation_summary.csv (make_fig_appendix_e.py) |

## Tables
Thesis tables are typed from the saved result files. The result tables are in:
- `outputs/figures/tables/`: table_v2_performance_by_k, table_v2_friday_other_days, table_v2_random_baseline_percentiles, table_stability_by_k_4methods (script 22 and 25)
- `outputs/lofo/figures/`: table_main_k10_k20, table_reading_rule_counts (script 33)
- `outputs/lofo/analysis/`: round composition, summary, reading rule, random percentiles, stability summary, consensus overlap and web_attack ablation tables (scripts 31, 32, 37)
- `outputs/tables_consensus/`: consensus feature tables for Experiments 1 and 2 (script 34)

## Removed on 15 Oct 2026
The extra PNG figures that scripts 15, 25, 31 and 33 can draw, and older tables from superseded two-method scripts, were deleted because the thesis does not use them. Re-running script 25 (`25_v2_figures_and_tables.py`) or 33 (`33_lofo_figures.py`) recreates the figures in seconds from the saved results.
