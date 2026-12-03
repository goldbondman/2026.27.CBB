import pandas as pd, numpy as np, pathlib, json, io, requests, collections, math, hashlib
ROOT=pathlib.Path("data_recovery_r086"); OUT=pathlib.Path("r092_player_architecture"); OUT.mkdir(exist_ok=True)
V=["rima","mida","tpa","fta","orb","ast","tov","fga_trans","pts_trans","pts_unast"]
E=[("rim_pct","rimm","rima"),("mid_pct","midm","mida"),("three_pct","tpm","tpa"),("ft_pct","ftm","fta")]
F=list(dict.fromkeys(["mins","pts","fga","fgm","ftm","rimm","midm","tpm"]+V))
K=V+[x[0] for x in E]
def sid(x):return str(x).removesuffix(".0")
def ratio(a,b):return a/b if b>0 else np.nan
def rate(v,expo):
 return np.array([ratio(v[k]*2100,expo) for k in V]+[ratio(v[m],v[a]) for k,m,a in E])
def points(z,m):return (2*z[0]*np.nan_to_num(z[10])+2*z[1]*np.nan_to_num(z[11])+3*z[2]*np.nan_to_num(z[12])+z[3]*np.nan_to_num(z[13]))*m/30
def role(v):
 m=v["mins"];u=(v["fga"]+.475*v["fta"]+v["tov"])*30/m
 if u<7:return "LOW_USE"
 if v["ast"]*30/m>=4:return "CREATOR"
 if v["fga"]>=8 and v["tpa"]/v["fga"]>=.45:return "SPACER"
 if v["fga"]>=8 and v["rima"]/v["fga"]>=.55:return "RIM"
 if v["orb"]*30/m>=2.5:return "OREB"
 return "BALANCED"
def agg(rows):return {k:sum(r[k] for r in rows) for k in F}
def source(url):
 r=requests.get(url,timeout=120);r.raise_for_status()
 return pd.read_parquet(io.BytesIO(r.content)),hashlib.sha256(r.content).hexdigest()
def norm(x):return np.array(x,dtype=float)
def clip(x):return np.r_[np.maximum(0,x[:10]),np.clip(x[10:],0,1)]
def accumulate(dic,key,y,p):
 if not np.isfinite(y) or not np.isfinite(p):return
 a=dic.setdefault(key,[0,0.0]);a[0]+=1;a[1]+=abs(y-p)
qa=[];results=[];team_results=[];pos_results=[];all_profiles=[]
import re, itertools
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error
CONF=json.loads((ROOT/"r092_conference_reference.json").read_text())["rows"]
def normname(x):return re.sub(r"[^a-z0-9]","",str(x).lower().replace("&","and"))
def confmap(year):
 d=collections.defaultdict(set);season=f"{year-1}-{str(year)[-2:]}:"
 for name,aliases,confs,div in CONF:
  vals=[x.strip()[len(season):] for x in confs.split("|") if x.strip().startswith(season)]
  if len(set(vals))==1:
   d[normname(name)].add(vals[0])
 return {k:next(iter(v)) for k,v in d.items() if len(v)==1}
def chooseconf(e,n,cm):
 vals=set()
 for rec in (e,n):
  for k in ("team_name","team_location","team_short_display_name","team_display_name","team","team_ncaa_name","team_school","team_espn_name","team_name_short"):
   if k in rec and pd.notna(rec[k]) and normname(rec[k]) in cm: vals.add(cm[normname(rec[k])])
 return next(iter(vals)) if len(vals)==1 else "UNKNOWN"
def p200(x):
 x=np.clip(np.nan_to_num(x),0,40)
 if len(x)<5:return None
 if x.sum()<=0:x=np.ones(len(x))
 for _ in range(50):
  delta=200-x.sum()
  if abs(delta)<1e-7:return x
  free=x<40-1e-9 if delta>0 else x>1e-9
  if not free.any():break
  x[free]=np.clip(x[free]+delta/free.sum(),0,40)
 return x if abs(x.sum()-200)<1e-4 else None
def fitridge(X,y,alpha=30):return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,y)
def finite(x):return np.nan_to_num(np.array(x,dtype=float),nan=0,posinf=0,neginf=0)
def addacc(d,key,b,a,y):
 if not all(np.isfinite([b,a,y])):return
 s=d.setdefault(key,[0,0.,0.]);s[0]+=1;s[1]+=abs(y-b);s[2]+=abs(y-a)
def score(z):return np.array([2*z[0]*z[10],2*z[1]*z[11],3*z[2]*z[12],z[3]*z[13]])
def logitfit(X,y):return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=200)).fit(X,y) if len(set(y))>1 else None
previous={}; data={}; allgames={}; stats={}; profiles=[]; coverage=[]
for year in [2025,2026]:
 cm=confmap(year)
 p=pd.read_parquet(ROOT/f"ncaa_mbb_player_box_{year}.parquet")
 ro=pd.read_parquet(ROOT/f"ncaa_mbb_team_rosters_{year}.parquet")
 rmap={}
 for (t,pid),a in ro.groupby(["team_id","player_id"]):
  if len(a)==1:rmap[(sid(t),sid(pid))]=str(a.iloc[0]["position"])
 espn,es_sha=source(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_team_boxscores/team_box_{year}.parquet")
 ncaa,nc_sha=source(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_team_box/ncaa_mbb_team_box_{year}.parquet")
 es={}; nc={}
 for r in espn.to_dict("records"):
  if pd.isna(r.get("game_id")) or pd.isna(r.get("team_id")):continue
  k=(sid(r["game_id"]),sid(r["team_id"]))
  if k in es:es[k]=None
  else:es[k]=r
 for r in ncaa.to_dict("records"):
  if pd.isna(r.get("espn_game_id")) or pd.isna(r.get("team_espn_team_id")):continue
  k=(sid(r["espn_game_id"]),sid(r["team_espn_team_id"]))
  if k in nc:nc[k]=None
  else:nc[k]=r
 p=p.dropna(subset=["espn_game_id","team_espn_team_id","team_ncaa_team_id","player_id"]+F)
 p=p[(p[F]>=0).all(axis=1)&(p.mins<=40.1)&(p.pts==2*p.fgm+p.tpm+p.ftm)&(p.rima+p.mida+p.tpa==p.fga)&(p.rimm+p.midm+p.tpm==p.fgm)&(p.rimm<=p.rima)&(p.midm<=p.mida)&(p.tpm<=p.tpa)&(p.ftm<=p.fta)]
 p=p[~p.duplicated(["espn_game_id","team_espn_team_id","player_id"],keep=False)]
 boxes={}; rejected=0; posmatch=0; plcount=0
 for (gid,tid),a in p.groupby(["espn_game_id","team_espn_team_id"],sort=False):
  k=(sid(gid),sid(tid));e=es.get(k);n=nc.get(k)
  if not e or not n or pd.isna(e.get("team_score")) or pd.isna(n.get("pts")) or pd.isna(e.get("opponent_team_id")):rejected+=1;continue
  if e["team_score"]!=n["pts"] or e["opponent_team_score"]!=n.get("d_pts") or a.pts.sum()!=e["team_score"] or abs(a.mins.sum()-200)>2:rejected+=1;continue
  date=pd.to_datetime(e.get("game_date_time",e.get("game_date")),utc=True,errors="coerce")
  if pd.isna(date):rejected+=1;continue
  pp={}
  for r in a.to_dict("records"):
   pid=sid(r["player_id"]); pos=rmap.get((sid(r["team_ncaa_team_id"]),pid),"UNKNOWN");posmatch+=pos!="UNKNOWN";plcount+=1
   r["pos"]=pos;pp[pid]=r
  v=agg(list(pp.values()))
  pace=e["field_goals_attempted"]+.475*e["free_throws_attempted"]-e["offensive_rebounds"]+e["total_turnovers"]
  if not np.isfinite(pace) or pace<=0:rejected+=1;continue
  boxes[k]={"p":pp,"v":v,"date":date.date().isoformat(),"o":sid(e["opponent_team_id"]),"pace":float(pace),"pts":float(e["team_score"]),"opppts":float(e["opponent_team_score"]),"conf":chooseconf(e,n,cm)}
 games=[]
 for (g,t),b in boxes.items():
  o=b["o"];other=boxes.get((g,o))
  if other and other["o"]==t and other["pts"]==b["opppts"] and t<o and other["date"]==b["date"]:
   pace=(b["pace"]+other["pace"])/2;b["pace"]=other["pace"]=pace;games.append((b["date"],g,t,o))
 games.sort()

 H=collections.defaultdict(list);P=collections.defaultdict(list);rating=collections.defaultdict(lambda:1500.)
 allowed=collections.defaultdict(list);league=[];rolemem=collections.defaultdict(list)
 recs=[];gameinfo=[];q=collections.Counter()
 def ds(t):
  a=allowed[t]
  if len(a)<3 or len(league)<10:return None
  z=np.array(a);g=np.array(league)
  return (np.nansum(z,0)+5*np.nanmean(g,0))/(np.isfinite(z).sum(0)+5)
 for date,group in itertools.groupby(games,key=lambda x:x[0]):
  pending=[];chg=collections.defaultdict(float)
  for _,gid,t,o in group:
   aa=boxes[(gid,t)]["pts"];bb=boxes[(gid,o)]["pts"];e=1/(1+10**((rating[o]-rating[t])/400));d=20*((aa>bb)-e);chg[t]+=d;chg[o]-=d
   for t1,o1 in [(t,o),(o,t)]:
    cur=boxes[(gid,t1)];h=H[t1];oh=H[o1];env=ds(o1);q["known_conf" if cur["conf"]!="UNKNOWN" else "unknown_conf"]+=1
    if len(h)>=3 and len(oh)>=3:
     L=h[-7:];m=len(L);pace=np.mean([np.mean([x["pace"] for x in h[-5:]]),np.mean([x["pace"] for x in oh[-5:]])])
     top=pace*(np.mean([x["pts"]/x["pace"] for x in h[-3:]])+np.mean([x["opppts"]/x["pace"] for x in oh[-3:]]))/2
     ids=sorted(set().union(*(x["p"] for x in L)));player=[]
     for pid in ids:
      pp=[(x["p"][pid],x["pace"],x["oppelo"]) for x in L if pid in x["p"]];v=agg([x[0] for x in pp])
      if v["mins"]<=0:continue
      # shrink conversion to pooled league-like priors for all models; no future attempts.
      base=finite(rate(v,sum(a["mins"]*b for a,b,_ in pp)));base[10:]=[(v[k]+20*prior)/(v[a]+20) for (k,a),prior in zip([("rimm","rima"),("midm","mida"),("tpm","tpa"),("ftm","fta")],[.55,.38,.33,.72])]
      mins=np.array([x["p"].get(pid,{}).get("mins",0) for x in L]);last=mins[-1];recent=mins[-3:].mean();mean=mins.mean()
      # Strength translation proxy: prior opponent Elo difference as an explicit feature, not a universal multiplier.
      oldelo=np.average([b for _,_,b in pp],weights=[a["mins"] for a,_,_ in pp]);gap=(rating[o1]-oldelo)/100
      past=[x["env"] for x in L if x["env"] is not None];rel=np.zeros(14)
      if env is not None and past:
       pr=np.nanmean(past,0)
       rel[:10]=np.divide(env[:10],pr[:10],out=np.ones(10),where=np.isfinite(pr[:10])&(pr[:10]>0))-1
       rel[10:]=env[10:]-pr[10:]
      rel=np.clip(finite(rel),-1,1);cap=base.copy()
      # continuous archetype: volume and composition, no mutually exclusive role requirement.
      usage=base[0]+base[1]+base[2]+.475*base[3]+base[6];shot=max(.01,base[:3].sum())
      archetype=np.array([base[0]/shot,base[1]/shot,base[2]/shot,base[3]/max(.01,usage),base[5]/max(.01,usage),base[4],base[6]/max(.01,usage),base[7]/shot,base[9]/max(.01,score(base).sum()),usage])
      old=previous.get(pid);transfer=old is not None and old["team"]!=t1
      # strict observed source ID and single prior team, name verification not available in every source.
      a=cur["p"].get(pid);actualm=float(a["mins"]) if a else 0.;actualrate=finite(rate(a,a["mins"]*cur["pace"])) if a and a["mins"]>=10 else None
      if actualrate is not None:actualrate[10:]=[ratio(a[k],a[b]) for k,b in [("rimm","rima"),("midm","mida"),("tpm","tpa"),("ftm","fta")]]
      player.append({"id":pid,"base":base,"arch":archetype,"rel":rel,"gap":gap,"mean":mean,"last":last,"recent":recent,"sd":mins.std(),"n":len(pp),"w":m,"actualm":actualm,"actual":a,"actualrate":actualrate,"transfer":transfer,"old":old,"rating":rating[o1],"team":t1,"conf":cur["conf"],"oppconf":boxes[(gid,o1)]["conf"],"pace":pace})
     if len(player)>=5:
      weights=np.array([z["mean"] for z in player]);A=np.array([z["arch"] for z in player]);teamA=np.average(A,axis=0,weights=weights)
      leader=max(range(len(player)),key=lambda i:weights[i]*player[i]["arch"][-1]);lead=player[leader]
      for i,z in enumerate(player):
       comp=(teamA*weights.sum()-A[i]*weights[i])/max(1,weights.sum()-weights[i])
       z["comp"]=comp;z["teamA"]=teamA;z["lead"]=i==leader;z["minx"]=np.array([z["mean"],z["last"],z["recent"],z["sd"],z["n"]/z["w"],z["arch"][-1],z["gap"],z["w"]]);z["x0"]=np.r_[z["base"],z["gap"],z["rel"],z["base"][:10]*z["rel"][:10]];z["x1"]=np.r_[z["x0"],z["arch"],z["arch"]*z["rel"][:10]];z["x2"]=np.r_[z["x1"],comp,z["arch"]*comp];recs.append(z)
      # An actual missing leader is an outcome/diagnostic only, not pregame input.
      gameinfo.append({"gid":gid,"date":date,"team":t1,"opp":o1,"top":top,"pace":pace,"rows":player,"actual":cur["pts"],"actualpace":cur["pace"],"n":len(h),"elo":rating[t1]-rating[o1],"leader":leader,"unseen_minutes":max(0,200-sum(z["actualm"] for z in player)),"conf":cur["conf"],"oppconf":boxes[(gid,o1)]["conf"],"v":cur["v"]})
    pending.append((t1,o1,{**cur,"env":env,"oppelo":rating[o1]},rate(cur["v"],cur["pace"]*200)))
  for t,o,b,a in pending:
   H[t].append(b);allowed[o].append(a);league.append(a)
   for pid,p in b["p"].items():P[pid].append((t,p,b["pace"],b["oppelo"],b["conf"]))
  for t,d in chg.items():rating[t]+=d
 data[year]=recs;allgames[year]=gameinfo
 coverage.append({"year":year,"paired_games":len(games),"player_targets":len(recs),"team_targets":len(gameinfo),"conference":dict(q),"espn_sha256":es_sha,"ncaa_sha256":nc_sha})
 if year==2025:
  for pid,L in P.items():
   if len(set(x[0] for x in L))!=1:continue
   v=agg([x[1] for x in L])
   if v["mins"]<100:continue
   previous[pid]={"team":L[0][0],"conf":L[-1][4],"elo":float(np.mean([x[3] for x in L])),"rate":finite(rate(v,sum(x[1]["mins"]*x[2] for x in L))),"mins":v["mins"]}

# Fit 2024-25 only. Report 2025-26 separately; historical archive is already research-consumed.
train=data[2025];test=data[2026]
minute=fitridge([z["minx"] for z in train],[z["actualm"] for z in train])
good=[z for z in train if z["actualrate"] is not None]
# volume-only learned adjustment; target rates normalized to 70 possessions, 30 minutes.
models={k:fitridge([z[k] for z in good],[z["actualrate"][:10] for z in good],alpha=100) for k in ["x0","x1","x2"]}
# Prior 2025-26 holdout predictions, batch inference.
for k,mod in models.items():
 vals=np.maximum(0,mod.predict([z[k] for z in test]))
 for z,v in zip(test,vals):z[k+"pred"]=v
for z,m in zip(test,minute.predict([z["minx"] for z in test])):z["mpred"]=float(m)
metrics={};denial={};trans={};minutes={};event={};gamepred={};risk={};repl={};cal=[]
def pathpred(z,k):
 a=z["base"].copy();a[:10]=z[k+"pred"];a[10:]=np.clip(a[10:]+.5*z["rel"][10:],0,1);return a
# Dev-only logistic scoring-path denial using pregame features; historical current minutes never used for predictors.
def denial_features(z):
 b=score(z["base"])*z["mean"]/30*z["pace"]/70;i=int(np.argmax(b))
 return np.r_[b[i],z["rel"][i],z["rel"][10+i],z["gap"],z["arch"][-1],z["mean"],i]
def denied(z):
 if not z["actual"]:return None
 b=score(z["base"])*z["mean"]/30*z["pace"]/70;i=int(np.argmax(b))
 a=z["actual"];pts=np.array([2*a["rimm"],2*a["midm"],3*a["tpm"],a["ftm"]])
 return int(pts[i]<=b[i]-4)
gd=[z for z in train if z["mean"]>=10 and z["actual"]];dm=logitfit([denial_features(z) for z in gd],[denied(z) for z in gd]);prior=np.mean([denied(z) for z in gd])
td=[z for z in test if z["mean"]>=10 and z["actual"]];probs=dm.predict_proba([denial_features(z) for z in td])[:,1]
for z,p in zip(td,probs):
 y=denied(z);q=denial.setdefault("ALL",[0,0.,0.]);q[0]+=1;q[1]+=(prior-y)**2;q[2]+=(p-y)**2
 b=min(9,int(p*10));q=denial.setdefault("BIN"+str(b),[0,0.,0.]);q[0]+=1;q[1]+=p;q[2]+=y
for z in test:
 if z["actualrate"] is not None:
  for i,k in enumerate(V):
   for mode in ["x0","x1","x2"]:addacc(metrics,(mode,k),z["base"][i],z[mode+"pred"][i],z["actualrate"][i])
   addacc(metrics,("continuous_vs_strength",k),z["x0pred"][i],z["x1pred"][i],z["actualrate"][i])
   addacc(metrics,("complement_vs_continuous",k),z["x1pred"][i],z["x2pred"][i],z["actualrate"][i])
  if z["old"] and z["mean"]>=10 and z["w"]<=5:
   for i,k in enumerate(V):
    old=z["old"]["rate"][i];b=z["base"][i];mix=.75*b+.25*old
    addacc(trans,("TRANSFER" if z["transfer"] else "RETURNER",k),b,mix,z["actualrate"][i])
    if z["transfer"] and z["old"]["conf"]!="UNKNOWN" and z["conf"]!="UNKNOWN":
     addacc(trans,("CROSS_CONF" if z["old"]["conf"]!=z["conf"] else "SAME_CONF",k),b,mix,z["actualrate"][i])
# Per-team minutes budget and game score bridge.
def recordgames(year,hold):
 out=collections.defaultdict(dict)
 for g in allgames[year]:
  Z=g["rows"];b=p200(np.array([z["mean"] for z in Z]));r=p200(np.array([.5*z["recent"]+.5*z["last"] for z in Z]));m=p200(np.array([z["mpred"] for z in Z])) if hold else None
  if b is None or r is None or (hold and m is None):continue
  for i,z in enumerate(Z):
   if hold:
    addacc(minutes,("RECENCY","MIN"),b[i],r[i],z["actualm"]);addacc(minutes,("LEARNED","MIN"),b[i],m[i],z["actualm"])
  P=np.array([z["base"] for z in Z]);adj=P.copy()
  for i,z in enumerate(Z):
   adj[i,:10]=np.maximum(0,z["base"][:10]*(1+.5*z["rel"][:10]));adj[i,10:]=np.clip(z["base"][10:]+.5*z["rel"][10:],0,1)
  # sum player scoring expected at predicted pace.
  def s(M,X):return sum(score(a).sum()*mi/30*g["pace"]/70 for a,mi in zip(X,M))
  pred={"TOP":g["top"],"PLAYER":s(b,adj),"BASE":s(b,P),"RECENCY":s(r,adj)}
  pred.update({"BLEND25":.75*pred["TOP"]+.25*pred["PLAYER"],"BLEND50":.5*pred["TOP"]+.5*pred["PLAYER"],"DELTA50":pred["TOP"]+.5*(pred["PLAYER"]-pred["BASE"])})
  if hold:
   X=np.array([pathpred(z,"x2") for z in Z]);pred["LEARNED_PLAYER"]=s(m,X);pred["LEARNED_BLEND25"]=.75*pred["TOP"]+.25*pred["LEARNED_PLAYER"]
   # Historical missing-leader oracle diagnostic, not an availability forecast.
   i=g["leader"]
   if Z[i]["actualm"]==0 and b[i]>=15:
    alt=b.copy();alt[i]=0
    rem=np.arange(len(Z))!=i
    a=p200(alt[rem])
    if a is not None:
     # p200 may allocate only across remaining candidates; compare teammate minute errors.
     for j,val in zip(np.flatnonzero(rem),a):addacc(repl,("MISSING_LEADER_ORACLE","MIN"),b[j],val,Z[j]["actualm"])
   # Box-score event calibration proxy: expected volumes; not true mutually exclusive possession events.
   agg0=np.sum(P*b[:,None],axis=0)/30*g["pace"]/70;agg1=np.sum(X*m[:,None],axis=0)/30*g["pace"]/70
   for i,k in enumerate(V):addacc(event,("VOLUME",k),agg0[i],agg1[i],g["v"][k])
   # Aggregate conversion weighted by attempts, for simulation.
   A=np.sum(X*m[:,None],axis=0)/30*g["pace"]/70
   make=np.array([sum(x[i]*x[i+10]*mi/30*g["pace"]/70 for x,mi in zip(X,m)) for i in range(4)])
   probs=np.divide(make,A[:4],out=np.array([.55,.38,.33,.72]),where=A[:4]>0)
   g["events"]=(A,probs)
  out[g["gid"]][g["team"]]=(g,pred)
 return out
D=recordgames(2025,False);T=recordgames(2026,True)
def evalgames(D):
 out={}
 for gid,side in D.items():
  if len(side)!=2:continue
  (g,p),(h,q)=sorted(side.values(),key=lambda x:x[0]["team"]);y=np.array([g["actual"],h["actual"]]);stage="EARLY" if min(g["n"],h["n"])<8 else "MID" if min(g["n"],h["n"])<16 else "LATE"
  for k in p:
   x=np.array([p[k],q[k]])
   for tag in ["ALL",stage]:
    z=out.setdefault((tag,k),[0,0.,0.,0.,0.]);z[0]+=1;z[1]+=abs(np.diff(x)[0]-np.diff(y)[0]);z[2]+=abs(x.sum()-y.sum());z[3]+=np.abs(x-y).mean();z[4]+=float(np.sign(np.diff(x)[0])==np.sign(np.diff(y)[0]))
 return out
de=evalgames(D);ho=evalgames(T);choices={}
for stage in ["EARLY","MID","LATE"]:
 for metric,i in [("margin",1),("total",2),("score",3),("winner",4)]:
  opts=[(k,v) for (s,k),v in de.items() if s==stage and v[0]>=100]
  if opts:choices[(stage,metric)]=min(opts,key=lambda kv:(1 if i!=4 else -1)*kv[1][i]/kv[1][0])[0]
adaptive=[]
for (stage,metric),k in choices.items():
 i={"margin":1,"total":2,"score":3,"winner":4}[metric];b=ho[(stage,"TOP")];a=ho[(stage,k)];adaptive.append([stage,metric,k,a[0],b[i]/b[0],a[i]/a[0]])
# Segment simulator; uses box-derived trip proxy and approximate offensive rebound continuation.
# Draw shared tempo then first 3/4 and final 1/4; state-dependent variant is fixed heuristic, not calibrated actual game state.
rng=np.random.default_rng(92026)
def segment(N,g,shift=0,extraft=0):
 A,conv=g["events"];v=np.array([A[0],A[1],A[2],A[3]/2,A[6]])
 v=np.maximum(v,0);v[:3]*=np.array([1.,1.,1.]);n=len(N)
 p=np.tile(v/max(v.sum(),.01),(n,1));d=np.minimum(p[:,0]+p[:,1],np.maximum(0,shift))
 frac=np.divide(p[:,0],p[:,0]+p[:,1],out=np.zeros(n),where=p[:,0]+p[:,1]>0);p[:,0]-=d*frac;p[:,1]-=d*(1-frac);p[:,2]+=d
 f=np.minimum(p[:,2],np.maximum(0,extraft));p[:,2]-=f;p[:,3]+=f
 left=N.copy();pr=np.ones(n);draw=[]
 for j in range(4):
  chance=np.clip(np.divide(p[:,j],pr,out=np.zeros(n),where=pr>0),0,1);x=rng.binomial(left,chance);draw.append(x);left-=x;pr-=p[:,j]
 made=[rng.binomial(draw[i],float(np.clip(conv[i],0,1))) for i in range(3)]
 ft=rng.binomial(2*draw[3],float(np.clip(conv[3],0,1)))
 misses=sum(draw[:3])-sum(made);orb=np.clip(A[4]/max(1,sum(A[:3]*(1-conv[:3]))),0,.6)
 # one extra shot on ORB proxy; multiple rebounds ignored
 reb=rng.binomial(misses,orb);extra=rng.binomial(reb,float(conv[0]));return 2*made[0]+2*made[1]+3*made[2]+ft+2*extra
for gid,side in T.items():
 if len(side)!=2 or int(hashlib.sha256(gid.encode()).hexdigest()[:8],16)%5:continue
 (g,p),(h,q)=sorted(side.values(),key=lambda x:x[0]["team"])
 N=np.clip(np.rint(rng.normal((g["pace"]+h["pace"])/2,4,256)),45,95).astype(int);first=(N*.75).astype(int);last=N-first
 x=segment(first,g);y=segment(first,h);actual=g["actual"]-h["actual"]
 for mode in ["STATIC","STATE"]:
  diff=x-y
  if mode=="STATIC":sx=x+segment(last,g);sy=y+segment(last,h)
  else:
   # fixed late trailing 3PA shift, leading FT shift; extra possessions in close games; no actual score input.
   close=(np.abs(diff)<=8).astype(int);sx=x+segment(last+close,g,.06*(diff<-5),.035*((diff>0)&(diff<=8)));sy=y+segment(last+close,h,.06*(diff>5),.035*((diff<0)&(diff>=-8)))
  delta=sx-sy;pw=np.mean(delta>0)+.5*np.mean(delta==0);pb=np.mean(np.abs(delta)>=25);row=risk.setdefault(mode,[0,0.,0.,0.,0.]);row[0]+=1;row[1]+=(pw-(actual>0))**2;row[2]+=(pb-(abs(actual)>=25))**2;row[3]+=abs(delta.mean()-actual);row[4]+=abs((sx+sy).mean()-g["actual"]-h["actual"])
def outacc(d):return [[*k,n,b/n,a/n] for k,(n,b,a) in d.items()]
def outgame(d):return [[*k,v[0],*[x/v[0] for x in v[1:]]] for k,v in d.items()]
# Report actual unseen-minutes coverage, source IDs and conf match not certified.
(OUT/"summary.json").write_text(json.dumps({"coverage":coverage,"volume_models":outacc(metrics),"minutes":outacc(minutes),"replacement_oracle":outacc(repl),"transfer":outacc(trans),"denial":outgame({(k,):v for k,v in denial.items()}),"event_volume":outacc(event),"dev_game":outgame(de),"hold_game":outgame(ho),"adaptive":adaptive,"simulation":outgame({(k,):v for k,v in risk.items()}),"unseen_minutes_avg":{str(y):float(np.mean([g["unseen_minutes"] for g in allgames[y]])) for y in allgames},"method":"R092 historical two-season player architecture. Date-blocked pregame-only, 2025 fit, 2026 retrospective test. Player stats normalized per30 at 70 possessions. Ridge base+opponent Elo gap/allowance; add continuous role axes; add teammate weighted capability axes. Expected minutes from past games, capped 40 sum200; no verified injury/DNP at tip. Denial event predicted from prior features, actual appearance conditioned. Replacement oracle conditional on realized absence (not pregame forecast). Transfer ID match single prior team, no independent name/identity certification; fixed 25% prior carryover, no causal conference effects. Conference exact unique program-name proxy, unknown retained. Event calibration is box count proxy, not PBP. Simulation fixed late game heuristics with shared tempo and approximate ORB extra shot, not actual play-by-play state calibration. No market, no champion parity, no production changes."},allow_nan=False))
print("R092 complete",coverage,flush=True)
