# Trains the demo detectors and exports their trees for the browser app (prototype/).
# For every classifier (Random Forest, XGBoost) it builds 36 feature sets:
#   4 selection methods x 7 subset sizes (consensus subsets), 7 random subsets (draw 0 of the thesis baseline), and all 66 features.
# Training data: the Wednesday development rows (outer split, seed 2026), as in the thesis.
# Writes prototype/models.js, prototype/models_xgb.js and scripts/prototype_build/ref_predictions.json (for the browser check).
import json,base64,time,os,gc,numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
w=pd.read_parquet('data/processed/Wednesday_clean.parquet')
dev=np.load('outputs/splits/outer_development_indices.npy')
feats=[c for c in w.columns if c!='target']
Xd=w[feats].values.astype('float32')[dev]; yd=w['target'].values[dev]
n_pos=int((yd==1).sum()); n_neg=int((yd==0).sum())
cons=json.load(open('outputs/stability/consensus_subsets_by_k.json'))
rnd=json.load(open('outputs/evaluation/random_subset_baseline_subsets.json'))
KS=[5,10,15,20,30,40,50]
names={'mutual_information':'Mutual information','permutation_importance':'Permutation importance','gini_importance':'Gini importance','rfe_random_forest':'RFE (Random Forest)'}
sets={}
for m,lab in names.items():
    for k in KS: sets[f'{m}_{k}']=dict(label=f'{lab}, k = {k}',method=m,k=k,features=cons[m][str(k)])
for k in KS: sets[f'random_{k}']=dict(label=f'Random subset, k = {k}',method='random',k=k,features=rnd[f'k{k}_draw0'])
sets['all_66']=dict(label='All 66 features',method='all',k=66,features=feats)
txt=open('prototype/samples.js').read(); S=json.loads(txt.split('\nwindow.THESIS')[0][len('window.SAMPLES='):].rstrip().rstrip(';'))
SX={sk:(np.frombuffer(base64.b64decode(s['x']),dtype='float32').reshape(s['n'],66),np.frombuffer(base64.b64decode(s['y']),dtype='uint8')) for sk,s in S.items()}
b64=lambda a: base64.b64encode(a.tobytes()).decode()
def pack(key,s,idx,F,T,L,R,P,roots,off,base=None):
    F,T,L,R,P=[np.concatenate(a) for a in (F,T,L,R,P)]
    d=dict(label=s['label'],method=s['method'],k=s['k'],features=s['features'],featIdx=idx,nodes=int(off),roots=roots,f=b64(F),t=b64(T),l=b64(L),r=b64(R),p=b64(P))
    if base is not None: d['base']=base
    return d
rf_out={};xg_out={};ref={'rf':{},'xgb':{}}
CACHE='/tmp/pbcache'; os.makedirs(CACHE,exist_ok=True)  # one file per feature set, so an interrupted run can be resumed
for key,s in sets.items():
    cf=f'{CACHE}/{key}.json'
    if os.path.exists(cf):
        c=json.load(open(cf)); rf_out[key]=c['rf']; xg_out[key]=c['xgb']; ref['rf'][key]=c['rrf']; ref['xgb'][key]=c['rxg']; print(key,'cached',flush=True); continue
    idx=[feats.index(f) for f in s['features']]; t0=time.time()
    # ---- Random Forest (50 trees, balanced; depth and leaf size limited to keep the page small)
    m=RandomForestClassifier(n_estimators=50,random_state=2026,n_jobs=4,class_weight='balanced',max_depth=14,min_samples_leaf=10).fit(Xd[:,idx],yd)
    F=[];T=[];L=[];R=[];P=[];roots=[];off=0
    for e in m.estimators_:
        tr=e.tree_;n=tr.node_count;roots.append(off)
        f=tr.feature.astype('int16').copy();f[tr.children_left==-1]=-1
        F.append(f);T.append(tr.threshold.astype('float64'))
        L.append(np.where(tr.children_left>=0,tr.children_left+off,-1).astype('int32'));R.append(np.where(tr.children_right>=0,tr.children_right+off,-1).astype('int32'))
        v=tr.value[:,0,:];P.append((v[:,1]/v.sum(1)).astype('float32'));off+=n
    rf_out[key]=pack(key,s,idx,F,T,L,R,P,roots,off)
    pr={sk:m.predict_proba(X[:,idx])[:,1] for sk,(X,y) in SX.items()}
    ref['rf'][key]={sk:dict(p=[round(float(v),5) for v in q[:50]],pos=int((q>0.5).sum())) for sk,q in pr.items()}
    del m;gc.collect()
    # ---- XGBoost (thesis settings)
    g=XGBClassifier(n_estimators=100,max_depth=6,learning_rate=0.3,subsample=0.8,colsample_bytree=0.8,tree_method='hist',scale_pos_weight=n_neg/n_pos,random_state=2026,n_jobs=4,eval_metric='logloss').fit(Xd[:,idx],yd)
    bst=g.get_booster();df=bst.trees_to_dataframe()
    base=float(str(json.loads(bst.save_config())['learner']['learner_model_param']['base_score']).strip('[]'));bm=float(np.log(base/(1-base)))
    F=[];T=[];L=[];R=[];P=[];roots=[];off=0
    for tid,gr in df.groupby('Tree',sort=True):
        gr=gr.sort_values('Node');roots.append(off);pos={i:j for j,i in enumerate(gr['ID'])};leaf=(gr['Feature']=='Leaf').values
        F.append(np.array([-1 if l else int(str(ft)[1:]) for ft,l in zip(gr['Feature'],leaf)],dtype='int16'))
        T.append(np.where(leaf,0,gr['Split'].fillna(0)).astype('float32').astype('float64'))
        L.append(np.array([-1 if lf else pos[y]+off for y,lf in zip(gr['Yes'],leaf)],dtype='int32'));R.append(np.array([-1 if lf else pos[y]+off for y,lf in zip(gr['No'],leaf)],dtype='int32'))
        P.append(np.where(leaf,gr['Gain'],0).astype('float32'));off+=len(gr)
    xg_out[key]=pack(key,s,idx,F,T,L,R,P,roots,off,bm)
    pr={sk:g.predict_proba(X[:,idx])[:,1] for sk,(X,y) in SX.items()}
    ref['xgb'][key]={sk:dict(p=[round(float(v),5) for v in q[:50]],pos=int((q>0.5).sum())) for sk,q in pr.items()}
    json.dump(dict(rf=rf_out[key],xgb=xg_out[key],rrf=ref['rf'][key],rxg=ref['xgb'][key]),open(cf,'w'))
    del g;gc.collect()
    print(key,'RF nodes',rf_out[key]['nodes'],'XGB nodes',xg_out[key]['nodes'],round(time.time()-t0),'s',flush=True)
open('prototype/models.js','w').write('window.FEATURES='+json.dumps(feats)+';\nwindow.MODELS='+json.dumps(rf_out)+';\n')
open('prototype/models_xgb.js','w').write('window.MODELS_XGB='+json.dumps(xg_out)+';\n')
json.dump(ref,open('scripts/prototype_build/ref_predictions.json','w'))
print('done')
