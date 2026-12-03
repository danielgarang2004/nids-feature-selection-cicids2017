# Thesis figure: Friday DDoS recall and ROC-AUC by subset size (Chapter 5).
# Reads saved results only (outputs/evaluation). Usage: python make_fig_friday_ddos.py [output_prefix]
import sys, os
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
HERE = os.path.dirname(os.path.abspath(__file__))
U = os.path.join(HERE, '..', '..', 'outputs', 'evaluation') + os.sep
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'figs')
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, 'fig_friday_ddos')
d = pd.read_csv(U + 'v2_evaluation_runs.csv'); d = d[d.dataset == 'friday_ddos']
r1 = pd.read_csv(U + 'random_subset_baseline_runs.csv').rename(columns={'rf_seed': 'seed'}); r1['classifier'] = 'Random Forest'
r2 = pd.read_csv(U + 'v2_random_baseline_xgboost_runs.csv')
r = pd.concat([r1, r2]); r = r[r.dataset == 'friday_ddos']
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size':11,
                     'axes.spines.top': False, 'axes.spines.right': False})
S = [('Mutual Information', 'Mutual information', '#0072B2', 'o', '-'), ('Permutation importance', 'Permutation importance', '#D55E00', 's', '--'),
     ('Gini importance', 'Gini importance', '#009E73', '^', '-.'), ('RFE (Random Forest)', 'RFE (Random Forest)', '#CC79A7', 'D', ':')]
ks = [5, 10, 15, 20, 30, 40, 50]
fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.8))
for row, (metric, ylab, ylim) in enumerate([('recall', 'Recall (%)', (-2, 100)), ('roc_auc', 'ROC-AUC (%)', (50, 100))]):
    for col, c in enumerate(['Random Forest', 'XGBoost']):
        ax = axs[row, col]
        rd = r[r.classifier == c].groupby(['k', 'draw'])[metric].mean().unstack() * 100
        lo, hi = rd.min(axis=1).reindex(ks).values, rd.max(axis=1).reindex(ks).values
        x = range(len(ks))
        ax.fill_between(x, lo, hi, color='#bbbbbb', alpha=0.55, lw=0)
        ax.plot(x, rd.mean(axis=1).reindex(ks).values, color='#555555', lw=1.4, ls=':')
        cons = d[d.classifier == c].groupby(['method', 'k'])[metric].mean().unstack(0) * 100
        ax.axhline(cons.loc[66, 'Full-feature baseline (66)'], color='black', lw=1.2, ls=(0, (6, 3)))
        for key, lab, col_, m, ls in S:
            ax.plot(x, cons[key].reindex(ks).values, color=col_, marker=m, ls=ls, lw=1.9, ms=6)
        ax.set_xticks(list(x)); ax.set_xticklabels(ks); ax.set_ylim(*ylim)
        if metric == 'recall': ax.set_yticks(range(0, 101, 20))
        if row == 1: ax.set_xlabel('Subset size k')
        ax.set_title(c, loc='left', fontsize=11)
        if col == 0: ax.set_ylabel(ylab)
        ax.grid(axis='y', color='#dddddd', lw=0.6); ax.set_axisbelow(True)
h = [Patch(facecolor='#bbbbbb', alpha=0.55, label='Random subsets (range of 10 draws)'), Line2D([0], [0], color='#555555', lw=1.4, ls=':', label='Random subsets (mean)'),
     Line2D([0], [0], color='black', lw=1.2, ls=(0, (6, 3)), label='All 66 features')]
h += [Line2D([0], [0], color=col_, marker=m, ls=ls, lw=1.9, ms=7, label=l) for _, l, col_, m, ls in S]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(OUT + '.png', dpi=600, bbox_inches='tight')
