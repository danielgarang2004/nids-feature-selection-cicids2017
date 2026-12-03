import os, sys
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__))
FIGDIR=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'figs'); os.makedirs(FIGDIR, exist_ok=True)  # pass a folder name to write elsewhere, e.g. for a comparison
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
U=os.path.join(HERE,'..','..','outputs','evaluation','')
d=pd.read_csv(U+'v2_evaluation_runs.csv'); d=d[d.dataset=='wednesday_outer_test']
r1=pd.read_csv(U+'random_subset_baseline_runs.csv').rename(columns={'rf_seed':'seed'}); r1['classifier']='Random Forest'
r2=pd.read_csv(U+'v2_random_baseline_xgboost_runs.csv')
r=pd.concat([r1,r2]); r=r[r.dataset=='wednesday_outer_test']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
S=[('Mutual Information','Mutual information','#0072B2','o','-'),('Permutation importance','Permutation importance','#D55E00','s','--'),('Gini importance','Gini importance','#009E73','^','-.'),('RFE (Random Forest)','RFE (Random Forest)','#CC79A7','D',':')]
ks=[5,10,15,20,30,40,50]
fig,axs=plt.subplots(1,2,figsize=(6.3,3.5),sharey=True)
for ax,c in zip(axs,['Random Forest','XGBoost']):
    rd=r[r.classifier==c].groupby(['k','draw']).balanced_accuracy.mean().unstack()*100
    lo,hi=rd.min(axis=1).reindex(ks).values,rd.max(axis=1).reindex(ks).values
    x=range(len(ks))
    ax.fill_between(x,lo,hi,color='#bbbbbb',alpha=0.55,lw=0)
    ax.plot(x,rd.mean(axis=1).reindex(ks).values,color='#555555',lw=1.4)
    cons=d[d.classifier==c].groupby(['method','k']).balanced_accuracy.mean().unstack(0)*100
    full=cons.loc[66,'Full-feature baseline (66)']
    ax.axhline(full,color='black',lw=1.2,ls=(0,(6,3)))
    for key,lab,col,m,ls in S:
        ax.plot(x,cons[key].reindex(ks).values,color=col,marker=m,ls=ls,lw=1.9,ms=6)
    ax.set_xticks(list(x)); ax.set_xticklabels(ks); ax.set_xlabel('Subset size k')
    ax.set_title(c,loc='left',fontsize=11); ax.set_ylim(92,100.3)
    ax.grid(axis='y',color='#dddddd',lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel('Balanced accuracy (%)')
h=[Line2D([0],[0],color=col,marker=m,ls=ls,lw=1.9,ms=7,label=l) for _,l,col,m,ls in S]
h+=[Patch(facecolor='#bbbbbb',alpha=0.55,label='Random subsets (min to max of 10)'),Line2D([0],[0],color='#555555',lw=1.4,label='Random mean'),Line2D([0],[0],color='black',lw=1.2,ls=(0,(6,3)),label='All 66 features')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,fontsize=9.5,bbox_to_anchor=(0.5,-0.02),handlelength=2.4,columnspacing=1.0)
fig.tight_layout(rect=(0,0.22,1,1))
for ext in ('png','svg','pdf'): fig.savefig(os.path.join(FIGDIR,'fig_wednesday.'+ext),dpi=600,bbox_inches='tight')
