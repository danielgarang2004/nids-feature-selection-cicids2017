# Thesis figure: architecture of the experimental pipeline (Chapter 4). A drawn diagram; no data are read.
# Usage: python make_fig_pipeline.py [output_prefix]
import sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'figs')
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, 'fig_pipeline')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']})
boxes = [  # (title, body), row by row; the path runs left to right, then down on the right edge, then back to the left
    ('Raw CICIDS2017 files', 'CSV files,\nSHA-256 logged', '#f2f2f2'), ('Cleaning', 'scripts 01 and 28', '#e2e2e2'), ('Cleaned data', 'Parquet files,\n66 features', '#f2f2f2'),
    ('Data splits', 'outer and inner splits\n(exp. 1); 1,000-flow\nblocks (exp. 2)', '#f2f2f2'), ('Feature selection', 'MI, PI, Gini, RFE;\n20 inner splits each', '#e2e2e2'),
    ('Stability and consensus', 'selection frequency,\nJaccard, Kuncheva;\nconsensus subsets', '#f2f2f2'),
    ('Model training', 'RF and XGBoost;\n5 seeds per subset', '#e2e2e2'), ('Evaluation', 'recall, FPR, balanced\naccuracy, ROC-AUC,\nprecision, F1', '#f2f2f2'),
    ('Analysis and reporting', 'reading rule, percentiles,\ntables and figures', '#e2e2e2')]
fig, ax = plt.subplots(figsize=(7.0, 5.2)); ax.set_xlim(0, 7); ax.set_ylim(0, 5.2); ax.axis('off')
W, H = 2.0, 1.2; xs = [0.05, 2.5, 4.95]; ys = [3.8, 2.2, 0.6]
pos = []
for i, (t, b, c) in enumerate(boxes):
    r, k = divmod(i, 3); x, y = xs[k], ys[r]; pos.append((x, y))
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.02,rounding_size=0.06', fc=c, ec='black', lw=2.0))
    ax.text(x + W / 2, y + H - 0.28, t, ha='center', va='center', fontsize=10.5, fontweight='bold')
    ax.text(x + W / 2, y + 0.38, b, ha='center', va='center', fontsize=10.5, linespacing=1.15)
kw = dict(arrowstyle='-|>', lw=2.0, color='black', mutation_scale=14, shrinkA=0, shrinkB=0)
for i in range(8):
    (x1, y1), (x2, y2) = pos[i], pos[i + 1]
    if i % 3 != 2:
        ax.annotate('', xy=(x2 - 0.04, y2 + H / 2), xytext=(x1 + W + 0.04, y1 + H / 2), arrowprops=kw)
    else:  # down the right edge, across, down into the first box of the next row
        ym = y1 - 0.2
        ax.plot([x1 + W / 2, x1 + W / 2], [y1, ym], color='black', lw=2.0)
        ax.plot([x1 + W / 2, x2 + W / 2], [ym, ym], color='black', lw=2.0)
        ax.annotate('', xy=(x2 + W / 2, y2 + H + 0.04), xytext=(x2 + W / 2, ym), arrowprops=kw)
ax.text(3.5, 0.1, 'Random subsets and the full feature set enter at the training stage as references.', ha='center', fontsize=11, style='italic')
fig.savefig(OUT + '.png', dpi=600, bbox_inches='tight')
