import pandas as pd,numpy as np
d=pd.read_csv('matched.csv').dropna(subset=['spread']);print(d.date.min(),d.date.max())
for tag,z in [('all',d),('holdout',d[d.date>='2026-12-07']),('common',d.dropna(subset=['RCD_NETWORK']))]:
 print(tag,len(z))
 for k in ['base','rec','RCD_NETWORK','RCD_COMBINED']:
  x=z.dropna(subset=[k]);e=x[k]+x.spread;y=np.sign(e*(x.hs-x.aw+x.spread))
  def rec(m):return (sum(y[m]>0),sum(y[m]<0))
  print(k,'overall',rec(y!=0),'edge',rec(abs(e)<5),rec(abs(e)>=5),'margin',rec(abs(x[k])<5),rec(abs(x[k])>=5),'pace',end=' ')
  if k in ['base','rec']:
   other=x['base' if k=='rec' else 'rec']+x.spread
   print('agree',rec(e*other>0),'diff',rec(e*other<0))
  else:print()
 if tag!='all':
  # Equal vote per family: D1 Full, Recursive, component mean
  m=z[['base','rec']].copy();m['component']=z[['RCD_NETWORK','RCD_COMBINED','graph']].mean(1)
  votes=np.sign(m.add(z.spread,axis=0)).sum(axis=1)
  for i in [1,3]:
   y=np.sign(votes*(z.hs-z.aw+z.spread));print('votes',i,rec(abs(votes)==i))
s=pd.read_csv('../selector/input.csv').set_index('game_id')
x=d.set_index('game_id').join(s[['x0','x8','x13']]).dropna(subset=['x0'])
for m in [x.x0<5,x.x8>=6,x.x0>=15]:
 for k in ['rec','RCD_NETWORK','RCD_COMBINED']:
  y=np.sign((x[k]+x.spread)*(x.hs-x.aw+x.spread));print(k,sum(m),rec(m))
