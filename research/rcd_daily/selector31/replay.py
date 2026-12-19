import numpy as np,pandas as pd,json
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
df=pd.read_csv('input.csv')
ids=df.game_id.values
d=df.date.values;train=df.split.values=='validation';test=~train
names=['D1_FULL','CALIBRATION_ONLY','REC8_PATH_DIRECT','RCD_NETWORK','RCD_COMBINED','BLOWOUT_SCALE','RCD_GRAPH_SCORE']
def pair(k):
 h=df[k+'_home'].values;a=df[k+'_away'].values
 return np.stack([h-a,h+a],1)
P=np.stack([pair(k) for k in names],1);Y=pair('actual')
X=df[['x'+str(i) for i in range(15)]].values
pc=np.array([[df[f'pc{i}{j}'] for j in range(4)] for i in range(2)]).transpose(2,0,1)
gap=X[:,8];recent=X[:,13];gmap=dict(zip(ids,df.actual_pace))
out=df[['game_id','date','split']].copy()
def group(label,mask):
 return label,mask
bands={'close':abs(P[:,3,0])<5,'middle':(abs(P[:,3,0])>=5)&(abs(P[:,3,0])<15),'large':abs(P[:,3,0])>=15,'pace_gap':gap>=6,'high_recent':recent>=np.quantile(recent[train],.75),'REC8_diff':abs(P[:,2,0]-P[:,3,0])>=4}
def loss(x,j):
 return (np.sign(x)!=np.sign(Y[:,0,None])).astype(float) if j==0 else abs(x-Y[:,j-1,None])
rng=np.random.default_rng(31)
for j,key in enumerate(['winner','margin','total']):
 z=P[:,:,max(0,j-1)];L=loss(z,j)
 # fixed weights search 10% increments for all pairs
 W=np.array([np.eye(len(names))[i]*u/10+np.eye(len(names))[k]*(10-u)/10 for i in range(len(names)) for k in range(i+1,len(names)) for u in range(11)])
 wl=loss(z@W.T,j)[train].mean(0);w=W[wl.argmin()]
 # supervised model selection with relative loss against Network
 m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=35,random_state=31,max_features=.7).fit(X[train],(L-L[:,3:4])[train])
 risk=m.predict(X);idx=risk.argmin(1)
 soft=np.exp(-risk/(.05 if not j else 1));soft/=soft.sum(1,keepdims=True)
 pred={'Network':z[:,3],'Combined':z[:,4],'equal':z.mean(1),'50NC':z[:,3:5].mean(1),'optimized':z@w,'adaptive':z[np.arange(len(z)),idx],'soft':(z*soft).sum(1)}
 # conditionally apply Recursive, recent override or scale only when training band improves
 for tag,k,mask in [('recursive',2,bands['REC8_diff']),('recent',4,bands['high_recent']),('blow',5,bands['large'])]:
  pred[tag]=np.where(mask,z[:,k],z[:,3])
 if j==2:
  feat=np.c_[pc.mean(1),abs(pc[:,0]-pc[:,1]),np.minimum(pc[:,0,0],pc[:,1,0]),P[:,3,1]]
  x=StandardScaler().fit(feat[train]).transform(feat)
  target=np.array([gmap[i] for i in ids])
  p=Ridge(alpha=100).fit(x[train],target[train]).predict(x)
  baseline=pc[:,:,0].mean(1);mask=bands['pace_gap']&test
  print('pace',mask.sum(),*[abs(q[mask]-target[mask]).mean() for q in [baseline,p]])
  pred['pace']=z[:,3]+2*(p-baseline)
 print(key,'weights',dict(zip(names,w.round(2))))
 for k,x in pred.items():
  l=loss(x[:,None],j).ravel();out[key+k]=x
  diff=l-L[:,3];days=np.unique(d[test]);s=np.array([[diff[d==day].sum(),sum(d==day)] for day in days]);b=s[rng.integers(len(days),size=(2000,len(days)))].sum(1)
  print(k,round(1-l[test].mean() if not j else l[test].mean(),4),np.quantile(b[:,0]/b[:,1],[.025,.975]).round(3))
 for tag,mask in bands.items():
  i=L[mask&train].mean(0).argmin();a=L[mask&test].mean(0)
  print(tag,sum(mask&test),names[i],round(a[i],3),round(a[3],3),names[a.argmin()],round(a.min(),3))
 out[key+'choice']=np.array(names)[idx]
out.to_csv('choices.csv',index=False)
for side in [1,-1]:
 h=np.sign(P[:,3,0])*side>0;err=np.where(h,df.actual_home-df.RCD_NETWORK_home,df.actual_away-df.RCD_NETWORK_away)
 q=np.quantile(err[train],[.1,.5,.9]);print('side',side,q,'coverage',((err[test]>=q[0])&(err[test]<=q[2])).mean())
