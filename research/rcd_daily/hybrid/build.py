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
import pickle
pickle.dump((F,env['games'],env['box']),open('hybrid/data','wb'))
