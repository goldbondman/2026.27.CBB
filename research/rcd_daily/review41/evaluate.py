import pandas as pd,numpy as np
d=pd.read_csv('matched.csv');f=pd.read_csv('frozenmatched.csv')
g=pd.read_csv('../grade_20261218/game_grades.csv')
j=g.pivot(index='game_id',columns='model',values='pred_margin').rename(columns={'R082_D1_FULL':'base','R082_REC8_PATH_DIRECT':'rec','R082_BLOWOUT_SCALE':'blow'})
r=g.drop_duplicates('game_id').set_index('game_id')
j['date']='2026-12-18';j['hs']=r.actual_home;j['aw']=r.actual_away;j['spread']=r.home_spread
f=pd.concat([f,j.reset_index()],ignore_index=True)
def record(x):return [int(sum(x>0)),int(sum(x<0)),int(sum(x==0))]
for name,t in [('replay',d),('frozen',f),('nov',d[d.date<'2026-12-01']),('dec',d[d.date>='2026-12-01'])]:
 print(name)
 for k in ['base','rec','blow','RCD_NETWORK','RCD_COMBINED','CALIBRATION_ONLY']:
  if k not in t:continue
  z=t.dropna(subset=['spread',k]);e=z[k]+z.spread;cov=z.hs-z.aw+z.spread;y=e*cov
  print(k,len(z),record(y),'pass',sum(e==0),'edge',*[record(y[m]) for m in [abs(e)<5,abs(e)>=5]],'margin',*[record(y[m]) for m in [abs(z[k])<5,abs(z[k])>=5]],'line',*[record(y[m]) for m in [abs(z.spread)<5,abs(z.spread)>=5]])
  if name=='replay' and k in ['rec','base']:
   print('bins',[record(y[(abs(e)>=a)&(abs(e)<b)]) for a,b in [(0,2),(2,5),(5,8),(8,12),(12,100)]])
s=pd.read_csv('../selector/input.csv');p=pd.read_csv('../selector/choices.csv');print('split')
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
X=s[['x8','x9','x10','x11','x12','x13','x14']].values
tr=s.split=='validation';te=~tr
models=['D1_FULL','REC8_PATH_DIRECT','RCD_NETWORK','RCD_COMBINED','RCD_GRAPH_SCORE']
P=np.stack([s[k+'_home']-s[k+'_away'] for k in models],1);y=(s.actual_home-s.actual_away).values
L=abs(P-y[:,None]);miss=(L.min(1)>=10)
print('joint failure',miss[te].sum())
for label,mask in [('close',s.x0<5),('pace',s.x8>=6),('wide',s.x0>=15),('recent',s.x13>=s.x13[tr].quantile(.75)),('agree',np.sign(P).std(1)==0)]:
 z=mask&te;print(label,z.sum(),miss[z].sum(),miss[z].mean(),miss[te&~mask].mean(),L[z,2].mean(),L[z,1].mean())
for tag,l in [('margin',L),('winner',(np.sign(P)!=np.sign(y[:,None])).astype(float)),('total',abs(np.stack([s[k+'_home']+s[k+'_away'] for k in models],1)-(s.actual_home+s.actual_away).values[:,None]))]:
 m=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=30,random_state=41).fit(X[tr],l[tr]);risk=m.predict(X);i=risk.argmin(1);actual=l[np.arange(len(l)),i];sel=risk.min(1)<=np.quantile(risk[tr].min(1),.75)
 print(tag,'network',l[te,2].mean(),'adaptive',actual[te].mean(),'retain',sum(sel&te),actual[sel&te].mean(),'same network',l[sel&te,2].mean())
m=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=30,random_state=41).fit(X[tr],miss[tr]);print('failure auc',roc_auc_score(miss[te],m.predict(X[te])))
for label,x in [('favorite',np.where(P[:,2]>0,s.actual_home-s.RCD_NETWORK_home,s.actual_away-s.RCD_NETWORK_away)),('dog',np.where(P[:,2]<0,s.actual_home-s.RCD_NETWORK_home,s.actual_away-s.RCD_NETWORK_away))]:
 q=np.quantile(x[tr],[.1,.9]);print(label,q,(x[te]<q[0]).sum(),(x[te]>q[1]).sum())
