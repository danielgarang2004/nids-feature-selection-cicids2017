import os, sys
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE=os.path.dirname(os.path.abspath(__file__))
FIGDIR=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'figs'); os.makedirs(FIGDIR, exist_ok=True)  # pass a folder name to write elsewhere
U=os.path.join(HERE,'..','..','outputs','')
a=pd.read_csv(U+'stability/stability_by_k_4methods.csv')
b=pd.read_csv(U+'lofo/analysis/lofo_stability_summary.csv')
e1=a.pivot(index='k',columns='Method',values='Mean_Kuncheva')
e2=b.groupby(['Method','k']).Mean_Kuncheva.mean().unstack(0)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
S=[('Mutual Information','Mutual information','#0072B2','o','-'),('Permutation importance','Permutation importance','#D55E00','s','--'),('Gini importance','Gini importance','#009E73','^','-.'),('RFE (Random Forest)','RFE (Random Forest)','#CC79A7','D',':')]
fig,axs=plt.subplots(1,2,figsize=(6.3,3.1),sharey=True)
for ax,df,t in zip(axs,[e1,e2],['Experiment 1 (Wednesday development set)','Experiment 2 (mean of five rounds)']):
    for key,lab,c,m,ls in S:
        ax.plot(range(len(df.index)),df[key].values,color=c,marker=m,ls=ls,lw=1.6,ms=5.5,label=lab)
    ax.axhline(0,color='#555555',lw=0.9,ls=(0,(6,3)))
    ax.set_xticks(range(len(df.index)));ax.set_xticklabels(df.index)
    ax.set_xlabel('Subset size k');ax.set_title(t,loc='left',fontsize=10)
    ax.set_ylim(-0.08,1.05);ax.set_yticks([0,0.25,0.5,0.75,1.0]);ax.set_yticklabels(['0.00','0.25','0.50','0.75','1.00']);ax.grid(axis='y',color='#dddddd',lw=0.6);ax.set_axisbelow(True)
axs[0].set_ylabel("Mean Kuncheva index")
axs[0].text(6.1,0.015,'chance level',ha='right',va='bottom',fontsize=8,color='#555555')
h=[Line2D([0],[0],color=c,marker=m,ls=ls,lw=1.6,ms=5.5,label=l) for _,l,c,m,ls in S]
fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,-0.01),handlelength=2.6,columnspacing=1.2)
fig.tight_layout(rect=(0,0.08,1,1))
for ext in ('png','svg','pdf'): fig.savefig(os.path.join(FIGDIR,'fig_stability.'+ext),dpi=600,bbox_inches='tight')
print(e1.round(2).to_dict()['Permutation importance'], e2.round(2).to_dict()['Permutation importance'])
