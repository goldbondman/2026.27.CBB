from capability import *
from pathlib import Path
import sys,json
from scipy.optimize import nnls
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
src=Path('rcd_cycle/rcd_replay.py')
sys.path.insert(0,'rcd_cycle')
env={'__file__':str(src),'inputs':inputs}
code=src.read_text().split("print('games'")[0].replace('feat.append(f)',"""f['v']=np.stack([inputs(mu,O,A,hi,ai,th,ta),inputs(mu,O,A,ai,hi,ta,th)])
            f['actual']=actual
            feat.append(f)""")
exec(code,env)
F=env['feat']
def arr(k):return np.array([f[k] for f in F])
v=arr('v');base=arr('base');obs=arr('obs');dates=arr('date');venue=1-arr('neutral').astype(int)
tr=arr('split')=='train';va=arr('split')=='validation';te=arr('split')=='test'
W=[];diag={}
for j,k in enumerate(env['metrics']):
 X=v[:,: ,1:,j].reshape(-1,4);y=(arr('actual')[:,:,j]-v[:,:,0,j]).ravel()
 mask=np.repeat(tr,2)&np.isfinite(y);test=np.repeat(te,2)&np.isfinite(y)
 w=nnls(np.vstack([X[mask],np.eye(4)*10]),np.r_[y[mask],np.zeros(4)])[0];W.append(w.tolist())
 diag[k]=[np.mean(abs((X[:,:2].sum(1)-y)[test])),np.mean(abs((X@w-y)[test]))]
print('weights',np.round(W,2),'errors',diag)
D=np.array([design(x,W,b,n)[0] for x,b,n in zip(v,base,venue)])
Tt=np.array([design(x,W,b,n)[1] for x,b,n in zip(v,base,venue)])
rows={};cfg={'weights':W,'models':[]}
import pandas as pd
prior=pd.read_csv('rcd_cycle/out/heldout_predictions.csv').set_index('game_id').loc[arr('game_id')[te]]
for k in ['D1_FULL','CALIBRATION_ONLY','RCD_NETWORK','RCD_COMBINED']:
 h=prior[k+'_home'].values;a=prior[k+'_away'].values
 rows[k]=[np.abs(h-a-(obs[te,0]-obs[te,1])).mean(),np.abs(h+a-obs[te].sum(1)).mean()]
for index,(X,y,limits) in enumerate([(D,obs[:,0]-obs[:,1],[2,10,13,21,24,28,29,30]),(Tt,obs.sum(1),[1,9,12,20,23,27,28,29,57])]):
 def fit(x,mask,alpha):
  sc=StandardScaler().fit(x[mask]);m=Ridge(alpha=alpha).fit(sc.transform(x[mask]),(y-X[:,0])[mask]);c=m.coef_/sc.scale_;bias=m.intercept_-c@sc.mean_
  return x@c+bias+X[:,0],dict(coef=c.tolist(),bias=bias)
 choices=[]
 for n in limits:
  for alpha in [30,300,1000,3000]:
   pred,q=fit(X[:,:n],tr,alpha);choices.append((np.mean(abs(pred[va]-y[va])),n,alpha))
 loss,n,alpha=min(choices);pred,q=fit(X[:,:n],~te,alpha);cfg['models'].append(q)
 print('chosen',loss,n,alpha,'test',np.mean(abs(pred[te]-y[te])))
 for size in limits:
  _,_,pen=min(c for c in choices if c[1]==size);p,_=fit(X[:,:size],~te,pen)
  print(index,size,round(np.mean(abs(p[te]-y[te])),3))
print(rows)
json.dump(cfg,open('cycle2/config.json','w'))
# Exact correlations and stability across expanding chronological fits
direct=arr('direct');net=arr('network');x=np.concatenate([direct,net],axis=2)
x=np.c_[x[:,0]-x[:,1],base[:,0]-base[:,1],venue]
alpha=json.load(open('rcd_ops/fitted_linear_models.json'))['RCD_COMBINED_margin']['alpha']
coef=[]
for cutoff in ['2026-11-22','2026-11-26','2026-11-29','2026-12-03','2026-12-06']:
 m=dates<=cutoff;sc=StandardScaler().fit(x[m]);coef.append(Ridge(alpha=alpha).fit(sc.transform(x[m]),(obs[:,0]-obs[:,1]-x[:,-2])[m]).coef_)
print('sign changes',np.sum(np.ptp(np.sign(coef),axis=0)>0),x.shape,'rank',np.linalg.matrix_rank(x[~te]))
pd.DataFrame(np.array(coef).T).to_csv('cycle2/stability.csv')
# Side events, offensive high efficiency and defensive breakdown relative to pregame opponent strength
x=np.array([[features(side,W) for side in both] for both in v]).reshape(-1,28)
for label,y in [('90+',obs.ravel()>=90),('opponent +12 above baseline', (obs-base).ravel()>=12)]:
 m=np.repeat(~te,2);sc=StandardScaler().fit(x[m]);p=LogisticRegression(C=.01).fit(sc.transform(x[m]),y[m]).predict_proba(sc.transform(x[~m]))[:,1]
 print(label,y[~m].sum(),roc_auc_score(y[~m],p),np.mean((p-y[~m])**2),np.mean((y[m].mean()-y[~m])**2))
y=obs.ravel()>=90
for label,xx in [('score',base.reshape(-1,1)),('joint',np.c_[base.ravel(),x]),('capability',x)]:
 sc=StandardScaler().fit(xx[m]);lr=LogisticRegression(C=.01).fit(sc.transform(xx[m]),y[m]);p=lr.predict_proba(sc.transform(xx[~m]))[:,1]
 print(label,roc_auc_score(y[~m],p),np.mean((p-y[~m])**2))
 c=lr.coef_[0]/sc.scale_
 cfg[label]=dict(coef=c.tolist(),bias=float(lr.intercept_[0]-c@sc.mean_))
json.dump(cfg,open('cycle2/config.json','w'))
