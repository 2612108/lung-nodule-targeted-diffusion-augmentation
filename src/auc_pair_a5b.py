"""A5 addendum item 8: paired AUC difference B - D against the same 67 real nodules; bootstrap over participants of out-of-fold scores."""
import json, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
H="/data/paper17"; D=H+"/data"; Z=np.load(D+"/realism_feats.npz"); N=pd.read_csv(D+"/meta/nodules.csv"); N=N[(N.split=="train")&(N.ref==True)]; o=pd.concat([g for _,g in N.groupby("scan")]); s=((o.diameter>=3)&(o.diameter<6)).values
St=pd.read_csv(D+"/arms/sites.csv"); P=pd.read_csv(D+"/meta/scans.csv").set_index("scan").patient; host=[P[k] for k,g in St.groupby("scan") for _ in range(len(g))]; Fr=Z["Fr"][s]; g=np.r_[o.patient.values[s],host]; y=np.r_[np.zeros(len(Fr)),np.ones(1000)]
def oof(Fs):
    X=np.r_[Fr,Fs]; p=np.zeros(len(y))
    for tr,te in GroupKFold(5).split(X,y,g): c=StandardScaler().fit(X[tr]); p[te]=LogisticRegression(C=.01,max_iter=5000,class_weight="balanced").fit(c.transform(X[tr]),y[tr]).predict_proba(c.transform(X[te]))[:,1]
    return p
pb,pd_=oof(np.load(D+"/realism_feats_B.npy")),oof(Z["Fd"]); up,inv=np.unique(g,return_inverse=True); ix=[np.where(inv==i)[0] for i in range(len(up))]; r=np.random.RandomState(17); b=[]
while len(b)<2000:
    j=np.concatenate([ix[k] for k in r.randint(len(up),size=len(up))])
    if 0<y[j].sum()<len(j): b.append(roc_auc_score(y[j],pb[j])-roc_auc_score(y[j],pd_[j]))
R=dict(diff=float(roc_auc_score(y,pb)-roc_auc_score(y,pd_)),ci=[float(q) for q in np.percentile(b,[2.5,97.5])]); print(R); json.dump(R,open(H+"/results/auc_pair_a5b.json","w"))
