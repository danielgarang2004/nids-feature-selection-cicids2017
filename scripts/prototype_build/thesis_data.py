# Replaces window.THESIS in prototype/samples.js with the saved thesis results shown in the Results tab:
#  stability (experiments 1 and 2), experiment 1 results for every subset size and test condition, experiment 2 (hidden family) results.
import json,pandas as pd
t=open('prototype/samples.js').read(); head=t.split('\nwindow.THESIS=')[0]
st1=pd.read_csv('outputs/stability/stability_by_k_4methods.csv')
stab1={m:{int(r.k):round(r.Mean_Kuncheva,3) for r in g.itertuples()} for m,g in st1.groupby('Method')}
st2=pd.read_csv('outputs/lofo/analysis/lofo_stability_summary.csv').groupby(['Method','k']).Mean_Kuncheva.mean().reset_index()
stab2={m:{int(r.k):round(r.Mean_Kuncheva,3) for r in g.itertuples()} for m,g in st2.groupby('Method')}
ev=pd.read_csv('outputs/evaluation/v2_evaluation_summary.csv')
rows1=[[r.dataset,('Full-feature baseline (66)' if r.k==66 else r.method),int(r.k),round(r.recall_mean,2),round(r.fpr_mean,3),round(r.balanced_accuracy_mean,2),'xgb' if r.classifier=='XGBoost' else 'rf'] for r in ev.itertuples()]
rb=pd.read_csv('outputs/evaluation/v2_random_baseline_comparison.csv')
pv=rb.pivot_table(index=['classifier','dataset','k'],columns='metric',values='random_mean').reset_index()
for r in pv.itertuples():
    rows1.append([r.dataset,'Random subsets (mean of 10)',int(r.k),round(r.recall,2),None,round(r.balanced_accuracy,2),'xgb' if r.classifier=='XGBoost' else 'rf'])
h=pd.read_csv('outputs/lofo/lofo_evaluation_runs.csv'); h=h[h.eval_set=='hidden'].copy()
h['method']=h.method.replace({'Full-feature baseline':'Full-feature baseline (66)','Random subset':'Random subsets (mean of 10)'})
g=h.groupby(['hidden_family','classifier','method','k'])[['recall','fpr','balanced_accuracy']].mean().reset_index()
rows2=[[r.hidden_family,'xgb' if r.classifier=='XGBoost' else 'rf',r.method,int(r.k),round(100*r.recall,2),round(100*r.fpr,3),round(100*r.balanced_accuracy,2)] for r in g.itertuples()]
T=dict(stability=stab1,stability2=stab2,eval=rows1,hidden=rows2)
open('prototype/samples.js','w').write(head+'\nwindow.THESIS='+json.dumps(T)+';\n')
print(len(rows1),len(rows2),sorted(set(r[2] for r in rows2)))
