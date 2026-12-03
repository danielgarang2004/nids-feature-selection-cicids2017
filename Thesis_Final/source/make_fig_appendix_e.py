import os, sys
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__))
FIGDIR=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'figs'); os.makedirs(FIGDIR, exist_ok=True)  # pass a folder name to write elsewhere, e.g. for a comparison
from matplotlib.lines import Line2D
U=os.path.join(HERE,'..','..','outputs','lofo','')
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
S=[('Mutual Information','Mutual information','#0072B2','o'),('Permutation importance','Permutation importance','#D55E00','s'),('Gini importance','Gini importance','#009E73','^'),('RFE (Random Forest)','RFE (Random Forest)','#CC79A7','D')]
# ---- Figure E.1: flooding, recall against FPR
d=pd.read_csv(U+'lofo_evaluation_runs.csv'); d=d[(d.eval_set=='hidden')&(d.hidden_family=='flooding')]
g=d.groupby(['classifier','method','k'])[['recall','fpr']].mean()*100
fig,axs=plt.subplots(1,2,figsize=(6.3,3.2),sharey=True)
for ax,c in zip(axs,['Random Forest','XGBoost']):
    for key,lab,col,m in S:
        for k,fill in ((10,True),(20,False)):
            r=g.loc[(c,key,k)]
            ax.scatter(r.fpr,r.recall,s=70,marker=m,facecolor=col if fill else 'white',edgecolor=col,lw=1.9,zorder=3)
    for k,fill in ((10,True),(20,False)):
        r=g.loc[(c,'Random subset',k)]
        ax.scatter(r.fpr,r.recall,s=60,marker='P',facecolor='#555555' if fill else 'white',edgecolor='#555555',lw=1.2,zorder=3)
    r=g.loc[(c,'Full-feature baseline',66)]
    ax.scatter(r.fpr,r.recall,s=80,marker='*',color='black',zorder=4)
    ax.set_title(c,loc='left',fontsize=11); ax.set_xlabel('False-positive rate on benign traffic (%)')
    ax.set_xlim(0,1.1); ax.set_ylim(-2,44)
    ax.grid(color='#dddddd',lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel('Recall on hidden flooding family (%)')
h=[Line2D([0],[0],marker=m,color=col,ls='',ms=7,label=l) for _,l,col,m in S]
h+=[Line2D([0],[0],marker='P',color='#555555',ls='',ms=7,label='Random subsets (mean)'),Line2D([0],[0],marker='*',color='black',ls='',ms=9,label='All 66 features'),
    Line2D([0],[0],marker='o',color='#444444',ls='',ms=7,label='k = 10 (filled)'),Line2D([0],[0],marker='o',markerfacecolor='white',color='#444444',ls='',ms=7,label='k = 20 (open)')]
fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,fontsize=9.5,bbox_to_anchor=(0.5,-0.02),columnspacing=1.0)
fig.tight_layout(rect=(0,0.25,1,1))
for ext in ('png','svg','pdf'): fig.savefig(os.path.join(FIGDIR,'fig_flooding_fpr.'+ext),dpi=600,bbox_inches='tight')
# ---- Figure E.2: web_attack ablation
a=pd.read_csv(U+'analysis/web_attack_ablation_summary.csv')
a=a[a.parent=='PI-10'].copy()
a['feat']=a.variant.str.replace('PI-10 minus ','',regex=False)
a.loc[a.variant=='PI-10','feat']='none removed'
order=a[a.classifier=='Random Forest'].sort_values('recall_mean').feat.tolist()
fig,axs=plt.subplots(1,2,figsize=(6.3,3.4),sharey=True)
for ax,c in zip(axs,['Random Forest','XGBoost']):
    t=a[a.classifier==c].set_index('feat').loc[order]; y=list(range(len(t)))
    cols=['#D55E00' if f=='Fwd IAT Min' else ('black' if f=='none removed' else '#0072B2') for f in t.index]
    ax.hlines(y,0,t.recall_mean,color='#cccccc',lw=1)
    ax.scatter(t.recall_mean,y,c=cols,s=34,zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(order,fontsize=9)
    ax.set_xlim(0,100); ax.set_xlabel('Recall on hidden web_attack (%)'); ax.set_title(c,loc='left',fontsize=11)
    ax.grid(axis='x',color='#dddddd',lw=0.6); ax.set_axisbelow(True)
fig.tight_layout()
for ext in ('png','svg','pdf'): fig.savefig(os.path.join(FIGDIR,'fig_ablation.'+ext),dpi=600,bbox_inches='tight')
