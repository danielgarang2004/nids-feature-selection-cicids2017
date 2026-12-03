import json,base64,numpy as np,pandas as pd
feats=json.load(open('scripts/prototype_build/feats.json'))
w=pd.read_parquet('data/processed/Wednesday_clean.parquet'); te=np.load('outputs/splits/outer_test_indices.npy')
rng=np.random.RandomState(2026)
def pick(df,n,attack_n=None):
    if attack_n is None: return df.iloc[rng.choice(len(df),min(n,len(df)),replace=False)]
    a=df[df.target==1]; b=df[df.target==0]
    return pd.concat([a.iloc[rng.choice(len(a),attack_n,replace=False)],b.iloc[rng.choice(len(b),n-attack_n,replace=False)]]).sample(frac=1,random_state=1)
S={}
def add(key,label,df,note):
    X=df[feats].values.astype('float32'); y=df['target'].values.astype('uint8')
    S[key]=dict(label=label,n=len(df),attacks=int(y.sum()),note=note,x=base64.b64encode(X.tobytes()).decode(),y=base64.b64encode(y.tobytes()).decode())
add('wed','Wednesday test sample (same day as training)',pick(w.iloc[te],2500),'Random sample of 2,500 flows from the held-out Wednesday test set (natural mix).')
add('ddos','Friday DDoS sample (a different day)',pick(pd.read_parquet('data/processed/friday_ddos_clean.parquet'),2500),'Random sample of 2,500 flows from the Friday DDoS file (natural mix).')
add('portscan','Friday PortScan sample (unseen attack family)',pick(pd.read_parquet('data/processed/friday_portscan_clean.parquet'),2500),'Random sample of 2,500 flows from the Friday PortScan file (natural mix). Portscan was not in the training data.')
add('bot','Friday Morning bot sample (unseen attack family)',pick(pd.read_parquet('data/processed/friday_morning_clean.parquet'),2500,attack_n=500),'2,000 benign and 500 bot flows (bot enriched so that it can be seen). Bot was not in the training data.')
# thesis tables
st=pd.read_csv('outputs/stability/stability_by_k_4methods.csv')
stab={m:{int(r.k):round(r.Mean_Kuncheva,3) for r in g.itertuples()} for m,g in st.groupby('Method')}
ev=pd.read_csv('outputs/evaluation/v2_evaluation_summary.csv')
ev=ev[(ev.classifier=='Random Forest')]
rows=[]
for r in ev.itertuples():
    if r.k in (10,20,66): rows.append([r.dataset,r.method,int(r.k),round(r.recall_mean,2),round(r.fpr_mean,3),round(r.balanced_accuracy_mean,2)])
print(sorted(set(ev.dataset)),sorted(set(ev.method))[:12],len(rows))
open('prototype/samples.js','w').write('window.SAMPLES='+json.dumps(S)+';\nwindow.THESIS='+json.dumps(dict(stability=stab,eval=rows))+';\n')
