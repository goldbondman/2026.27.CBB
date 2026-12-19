import numpy as np
def inputs(mu,O,A,i,j,t,u):
    return np.stack([mu,O[i],A[j],t.reshape(4,2,10)[2,0],u.reshape(4,2,10)[2,1]])
def features(v,w):
    mu,o,d,r,s=v
    e=np.array(w).T*v[1:]
    off=e[0]+e[2];allow=e[1]+e[3]
    z=mu+off+allow
    z[:3]=np.maximum(0,z[:3]);z[3:6]=np.clip(z[3:6],0,100)
    value=np.array([3,2,1])/100
    paths=value*z[:3]*z[3:6]
    normal=value*(mu[:3]+off[:3])*(mu[3:6]+off[3:6])
    shares=normal/max(normal.sum(),1)
    # Marginal opportunities, conversion and their products
    opp=value*(z[:3]-mu[:3])*mu[3:6]
    conv=value*(z[3:6]-mu[3:6])*mu[:3]
    joint=value*(z[:3]-mu[:3])*(z[3:6]-mu[3:6])
    scale=np.array([5,5,6,5,5,5,5,3,5,5])
    a,b=off/scale,allow/scale
    agree=np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0)
    strength=(normal-value*mu[:3]*mu[3:6]).sum()
    den=paths-normal
    return np.r_[opp,conv,z[6:8]-mu[6:8],joint,agree[:8],strength*b[[4,6,7]],shares@den,shares.max(),np.sort(den)[:2].sum(),np.maximum(den,0).sum(),a[2]*b[2],a[7]*b[7]]
def design(v,w,base,venue):
    h,a=[features(x,w) for x in v]
    return np.r_[base[0]-base[1],venue,h-a],np.r_[sum(base),h+a,abs(h-a)]
def score(v,base,venue,config):
    result=[]
    for x,q in zip(design(v,config['weights'],base,venue),config['models']):
        result.append(x[0]+np.dot(x[:len(q['coef'])],q['coef'])+q['bias'])
    m,t=result
    return (t+m)/2,(t-m)/2

def probabilities(v,base,cfg):
    out={}
    for label in ['score','joint']:
        m=cfg[label]
        out[label]=[]
        for side,b in zip(v,base):
            x=[b] if label=='score' else np.r_[b,features(side,cfg['weights'])]
            out[label].append(float(1/(1+np.exp(-np.clip(np.dot(x,m['coef'])+m['bias'],-40,40)))))
    return out
