import pickle,numpy as np,pandas as pd,json
from scipy.linalg import qr
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
F,G,box=pickle.load(open('hybrid/data','rb'))
def a(k):return np.array([f[k] for f in F])
def mt(x):return np.c_[x[:,0]-x[:,1],x.sum(1)]
b=mt(a('base'));y=mt(a('obs'));dates=a('date');ids=a('game_id')
tr=a('split')=='train';va=a('split')=='validation';te=a('split')=='test'
v=a('v');d=a('direct').reshape(len(F),2,4,4,10);n=a('network')
P={};scores=[]
old=pd.read_csv('rcd_cycle/out/heldout_predictions.csv').set_index('game_id').reindex(ids)
for k in ['D1_FULL','CALIBRATION_ONLY','REC8_PATH_DIRECT','RCD_NETWORK','RCD_COMBINED']:
 P[k]=mt(old[[k+'_home',k+'_away']].values)
def fit(name,x,positive=False):
 x=x.reshape(len(F),2,-1);out=[]
 for j in range(2):
  X=np.c_[b[:,0],1-a('neutral'),x[:,0]-x[:,1]] if j==0 else np.c_[b[:,1],x.sum(1),abs(x[:,0]-x[:,1])]
  if positive and j:X=np.c_[b[:,1],x.sum(1)]
  Z=StandardScaler().fit_transform(X[tr]);ind=qr(Z,mode='economic',pivoting=True)[2][:np.linalg.matrix_rank(Z)];X=X[:,ind]
  def learn(mask,alpha):
   sc=StandardScaler().fit(X[mask]);m=Ridge(alpha=alpha,positive=positive).fit(sc.transform(X[mask]),(y-b)[mask,j]);return b[:,j]+m.predict(sc.transform(X)),m.coef_
  _,pen=min((abs(learn(tr,k)[0][va]-y[va,j]).mean(),k) for k in [30,300,1000,3000])
  p,c=learn(tr,pen);p[te]=learn(~te,pen)[0][te];out.append(p)
  if name=="Tempo" and j==1:
   sc=StandardScaler().fit(X[~te]);m=Ridge(alpha=pen).fit(sc.transform(X[~te]),(y-b)[~te,j]);coef=m.coef_/sc.scale_;json.dump(dict(ind=ind.tolist(),coef=coef.tolist(),bias=float(m.intercept_-coef@sc.mean_)),open("hybrid/tempo.json","w"))
  if j==0:
   co=np.stack([learn(dates<=cut,pen)[1] for cut in ['2026-11-22','2026-11-26','2026-11-29','2026-12-03','2026-12-06']])
   print(name,len(ind),'sign flips',sum(np.ptp(np.sign(co),axis=0)==2))
 P[name]=np.stack(out,1)
clean=np.concatenate([d[:,:,:,[0,1,3]].reshape(len(F),2,-1),n[:,:,:30],n[:,:,40:43]],2)
fit('Reduced',clean)
orient=np.array([1,1,1,1,1,1,1,-1,1,1])
positive=v[:,:,1:,:8]*orient[:8]
fit('Constrained',positive,True)
lookup={g['game_id']:g for g in G};byday=defaultdict(list)
for g in G:byday[g['date']].append(g)
stats=defaultdict(list);extra={};pace={}
for date,batch in sorted(byday.items()):
 avg={t:np.mean([z[0] for z in rows]) for t,rows in stats.items()};vals=np.array(list(avg.values()))
 rank=lambda t:np.mean(vals<=avg[t]) if t in avg else .5
 add=[]
 for g in batch:
  gid=g['game_id'];extra[gid]=[];pace[gid]=[];p=g['game_possessions']
  for t,o in [(g['h'],g['a']),(g['a'],g['h'])]:
   r=box[gid,t];q=box[gid,o];z=np.array(stats[t]);pct=rank(t)
   if len(z)>=3 and len(stats[o])>=3:
    other=np.array(stats[o]);s=other[other[:,1]//.34==pct//.34,2]
    extra[gid].append([pct,(s.sum()+5*other[:,2].mean())/(len(s)+5),other[:,2].mean(),z[:,3].mean(),other[:,4].mean(),z[:,3].mean()*other[:,4].mean()])
    pace[gid].append([z[:,5].mean(),z[-3:,5].mean(),z[:,5].std()])
   add.append((t,[100*r['points']/p,rank(o),100*q['points']/p-avg.get(o,105),100*q['stl']/p,100*q['tov']/p,g['home']['pace']]))
 for t,item in add:stats[t].append(item)
E=np.array([extra[i] for i in ids]);pc=np.array([pace[i] for i in ids])
fit('Tier',np.concatenate([positive.reshape(len(F),2,-1),E[:,:,:3]],2))
fit('TurnoverProxy',np.concatenate([positive.reshape(len(F),2,-1),E],2))
fit('Tempo',np.concatenate([positive.reshape(len(F),2,-1),pc],2))
for k in ['REC8_PATH_DIRECT','RCD_COMBINED','Constrained','Reduced','Tempo']:
 P['Network50_'+k]=(P[k]+P['RCD_NETWORK'])/2
for name,p in P.items():
 row=[name]
 for mask in [va,te]:row.extend(abs(p[mask]-y[mask]).mean(0));row.append(np.mean(p[mask,0]*y[mask,0]>0))
 scores.append(row)
df=pd.DataFrame(scores,columns=['variant','val_m','val_t','val_win','test_m','test_t','test_win']);print(df.round(3).to_string(index=False));df.to_csv('hybrid/results.csv',index=False)
# Separate downside logistic and empirical conditional residual distribution 
X=np.concatenate([positive.reshape(len(F)*2,-1),a('base').reshape(-1,1)],1)
for label,Y,xx in [('down12',(a('obs')-a('base')).ravel()<=-12,X),('blowout20',abs(y[:,0])>=20,np.c_[abs(b[:,0]),abs(mt(a('rec'))[:,0])])]:
 mask=np.repeat(te,len(Y)//len(te));sc=StandardScaler().fit(xx[~mask]);pred=LogisticRegression(C=.01).fit(sc.transform(xx[~mask]),Y[~mask]).predict_proba(sc.transform(xx[mask]))[:,1]
 print(label,Y[mask].sum(),np.mean((pred-Y[mask])**2),np.mean((Y[~mask].mean()-Y[mask])**2))
err=(y[:,0]-b[:,0])*np.sign(b[:,0]);bounds=np.quantile(err[~te],[.1,.9]);print('fav residual',bounds,'coverage',np.mean((err[te]>=bounds[0])&(err[te]<=bounds[1])))
g=pd.read_csv('grade_20261218/game_grades.csv');g=g[g.model.isin(['R082_D1_FULL','R082_REC8_PATH_DIRECT'])].copy();g['edge']=g.pred_margin+g.home_spread;g['agree']=g.groupby('game_id').edge.transform(lambda x:x.prod()>0)
g['band']=pd.cut(abs(g.edge),[0,2,5,100],right=False)
print(g.groupby(['model','agree','band','ats'],observed=True).size().unstack(fill_value=0))
print(g.groupby(['model','agree','ats']).size().unstack(fill_value=0))
pd.DataFrame({'game_id':ids[te],**{k+str(j):p[te,j] for k,p in P.items() for j in [0,1]}}).to_csv('hybrid/heldout.csv',index=False)
delta=abs(P['Tempo'][te,1]-y[te,1])-abs(P['RCD_NETWORK'][te,1]-y[te,1])
daily=pd.DataFrame(dict(date=dates[te],diff=delta)).groupby('date').agg(['sum','count']).values
samples=daily[np.random.default_rng(21).integers(len(daily),size=(5000,len(daily)))].sum(1)
print('tempo dates improved',sum(daily[:,0]<0),len(daily),'CI',np.quantile(samples[:,0]/samples[:,1],[.025,.975]))
print('mean margin hybrid + tempo team MAE',np.mean(np.maximum(abs(P['RCD_NETWORK'][te,0]-y[te,0]),abs(P['Tempo'][te,1]-y[te,1])))/2)
# Player sample, score each future attempt by exposure-weighted squared error
import glob
z=[]
for file in glob.glob('rcd_cycle/inputs/player/*.json'):
 t=json.load(open(file));z.append(pd.DataFrame(t['rows'],columns=t['fields']))
z=pd.concat(z);z['date']=pd.to_datetime(z.game_date).dt.strftime('%Y-%m-%d')
z=z.dropna(subset=['player_id','team_espn_team_id','espn_game_id']).sort_values('date')
res=[]
for _,g in z.groupby(['team_espn_team_id','player_id']):
 for day,r in g.groupby('date'):
  h=g[g.date<day]
  if day<'2026-12-07' or h.tpa.sum()<5 or r.tpa.sum()==0:continue
  res.append([r.tpa.sum(),r.tpm.sum()/r.tpa.sum(),h.tpm.sum()/h.tpa.sum(),(h.tpm.sum()+10)/(h.tpa.sum()+30),1/3])
w=np.array(res);print('player sample',len(w),'attempts',w[:,0].sum(),'raw shrunk fixed MSE',np.average((w[:,2:]-w[:,1:2])**2,weights=w[:,0],axis=0))
