# Thesis figure: hidden-family recall by subset size, flooding and web_attack rounds (Chapter 5).
# Reads saved results only (outputs/lofo). Usage: python make_fig_hidden_family.py [output_prefix]
import sys, os
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
U = os.path.join(HERE, '..', '..', 'outputs', 'lofo') + os.sep
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'figs')
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, 'fig_hidden_family')
d = pd.read_csv(U + 'lofo_evaluation_runs.csv'); d = d[d.eval_set == 'hidden']
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size':11,
                     'axes.spines.top': False, 'axes.spines.right': False})
S = [('Mutual Information', 'Mutual information', '#0072B2', 'o', '-'), ('Permutation importance', 'Permutation importance', '#D55E00', 's', '--'),
     ('Gini importance', 'Gini importance', '#009E73', '^', '-.'), ('RFE (Random Forest)', 'RFE (Random Forest)', '#CC79A7', 'D', ':')]
ks = [5, 10, 15, 20, 30, 40, 50]
fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.4))
for row, c in enumerate(['Random Forest', 'XGBoost']):
    for col, fam in enumerate(['flooding', 'web_attack']):
        ax = axs[row, col]
        s = d[(d.classifier == c) & (d.hidden_family == fam)]
        x = range(len(ks))
        for key, lab, col_, m, ls in S:
            v = s[s.method == key].groupby('k').recall.mean().reindex(ks) * 100
            ax.plot(x, v.values, color=col_, marker=m, ls=ls, lw=1.9, ms=6)
        rnd = s[s.method == 'Random subset'].groupby(['k', 'draw']).recall.mean().unstack().mean(axis=1).reindex(ks) * 100
        ax.plot(x, rnd.values, color='#555555', lw=1.4, ls=':')
        full = s[s.method == 'Full-feature baseline'].recall.mean() * 100
        ax.axhline(full, color='black', lw=1.2, ls=(0, (6, 3)))
        ax.set_xticks(list(x)); ax.set_xticklabels(ks); ax.set_ylim(-2, 100); ax.set_yticks(range(0, 101, 20))
        if row == 1: ax.set_xlabel('Subset size k')
        if col == 0: ax.set_ylabel('Recall on hidden family (%)')
        ax.set_title(f'{c}, hidden family: {fam}', loc='left', fontsize=11)
        ax.grid(axis='y', color='#dddddd', lw=0.6); ax.set_axisbelow(True)
h = [Line2D([0], [0], color=col_, marker=m, ls=ls, lw=1.9, ms=7, label=l) for _, l, col_, m, ls in S]
h += [Line2D([0], [0], color='#555555', lw=1.4, ls=':', label='Random subsets (mean)'), Line2D([0], [0], color='black', lw=1.2, ls=(0, (6, 3)), label='All 66 features')]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT + '.png', dpi=600, bbox_inches='tight')
