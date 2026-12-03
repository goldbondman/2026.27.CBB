import pandas as pd, numpy as np, pathlib, json, io, requests, collections, math, hashlib
ROOT=pathlib.Path("data_recovery_r086"); OUT=pathlib.Path("r094_cpi_replay"); OUT.mkdir(exist_ok=True)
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
      gameinfo.append({"gid":gid,"date":date,"team":t1,"opp":o1,"top":top,"pace":pace,"rows":player,"actual":cur["pts"],"actualpace":cur["pace"],"n":len(h),"elo":rating[t1]-rating[o1],"leader":leader,"unseen_minutes":max(0,200-sum(z["actualm"] for z in player)),"conf":cur["conf"],"oppconf":boxes[(gid,o1)]["conf"],"v":cur["v"],"env_coverage":int(env is not None)*sum(x["env"] is not None for x in L)/m})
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


# Reproduce the simple R092 TOP / BASE / PLAYER / RECENCY shadows, not the learned model.
def compilegames(year):
 sides=collections.defaultdict(list)
 for g in allgames[year]:
  Z=g["rows"];b=p200(np.array([z["mean"] for z in Z]));r=p200(np.array([.5*z["recent"]+.5*z["last"] for z in Z]))
  if b is None or r is None:continue
  P=np.array([z["base"] for z in Z]);adj=P.copy()
  for i,z in enumerate(Z):
   adj[i,:10]=np.maximum(0,z["base"][:10]*(1+.5*z["rel"][:10]));adj[i,10:]=np.clip(z["base"][10:]+.5*z["rel"][10:],0,1)
  def sc(M,X):return float(sum(score(a).sum()*mi/30*g["pace"]/70 for a,mi in zip(X,M)))
  stability=sum(min(z["mean"],z["last"]) for z in Z)/200
  support=sum(z["mean"]*z["n"]/z["w"] for z in Z)/200
  volatility=sum(z["mean"]*z["sd"] for z in Z)/200
  dependency=max(z["mean"]*z["arch"][-1] for z in Z)/max(.001,sum(z["mean"]*z["arch"][-1] for z in Z))
  sides[g["gid"]].append({"team":g["team"],"date":g["date"],"top":g["top"],"base":sc(b,P),"player":sc(b,adj),"recent":sc(r,adj),"n":g["n"],"elo":g["elo"],"pace":g["pace"],"stability":stability,"support":support,"volatility":volatility,"dependency":dependency,"coverage":g["env_coverage"],"actual":g["actual"]})
 games=[]
 for gid,ss in sides.items():
  if len(ss)!=2:continue
  a,b=sorted(ss,key=lambda s:s["team"])
  top=np.array([a["top"],b["top"]]);player=np.array([a["player"],b["player"]]);base=np.array([a["base"],b["base"]]);recent=np.array([a["recent"],b["recent"]]);y=np.array([a["actual"],b["actual"]])
  n=min(a["n"],b["n"]);stage="EARLY" if n<8 else "MID" if n<16 else "LATE"
  gap=abs(a["elo"]);stab=min(a["stability"],b["stability"]);support=min(a["support"],b["support"]);coverage=min(a["coverage"],b["coverage"]);dis=abs((top[0]-top[1])-(player[0]-player[1]));tdis=abs(top.sum()-player.sum())
  x=[min(n,30),gap,stab,support,max(a["volatility"],b["volatility"]),max(a["dependency"],b["dependency"]),coverage,dis,tdis,abs(top[0]-top[1]),abs(player[0]-player[1]),(a["pace"]+b["pace"])/2,abs((player-base).sum()),abs((player-base)[0]-(player-base)[1]),abs((recent-player)[0]-(recent-player)[1])]
  tags=[("STAGE",stage),("GAP","EXTREME" if gap>=150 else "MID" if gap>=75 else "SMALL"),("ROTATION","STABLE" if stab>=.85 else "VARIABLE"),("COVERAGE","FULL" if coverage>=.999 else "PARTIAL"),("DISAGREE","HIGH" if dis>=6 else "LOW")]
  games.append({"gid":gid,"date":a["date"],"x":x,"tags":tags,"top":top,"player":player,"base":base,"recent":recent,"y":y})
 return games
D=compilegames(2025);T=compilegames(2026)
W=np.array([0,.25,.5,.75,1])
def pred(g,w):return g["top"]+w*(g["player"]-g["top"])
def loss(x,y,obj):
 if obj=="margin":return abs((x[0]-x[1])-(y[0]-y[1]))
 if obj=="total":return abs(x.sum()-y.sum())
 if obj=="score":return np.abs(x-y).mean()
 return 1-(.5 if x[0]==x[1] else float((x[0]>x[1])==(y[0]>y[1])))
def losses(G,obj):return np.array([[loss(pred(g,w),g["y"],obj) for w in W] for g in G])
X=np.array([g["x"] for g in D]);Xt=np.array([g["x"] for g in T])
names=["MIN_PRIOR","ABS_ELO_GAP","MIN_ROTATION_OVERLAP","MIN_PARTICIPATION_SUPPORT","MAX_MINUTES_VOLATILITY","MAX_USAGE_CONCENTRATION","MIN_ENV_COVERAGE","MARGIN_DISAGREE","TOTAL_DISAGREE","ABS_TOP_MARGIN","ABS_PLAYER_MARGIN","PACE","TOTAL_MATCHUP_DELTA","MARGIN_MATCHUP_DELTA","RECENCY_MARGIN_DELTA"]
results=[];cohorts=[];rules=[];coefs={};selections={};detail={};CIs=[]
rng=np.random.default_rng(94001)
for obj in ["margin","total","score","winner"]:
 L=losses(D,obj);Lt=losses(T,obj);fixed=int(L.mean(0).argmin())
 # Conditional prediction of excess loss relative to fixed weight. Strong shrinkage with 1-SE-like tolerance.
 # Select only if predicted improvement exceeds predeclared practical threshold.
 model=make_pipeline(StandardScaler(),Ridge(alpha=500)).fit(X,L-L[:,[fixed]])
 p=model.predict(Xt);chosen=p.argmin(1);threshold=.10 if obj!="winner" else .01
 selected=np.where(p[np.arange(len(T)),chosen]<-threshold,chosen,fixed)
 stages={};stageindices=np.array([g["tags"][0][1] for g in D])
 for stage in ["EARLY","MID","LATE"]:
  ids=np.flatnonzero(stageindices==stage);cost=(L[ids].sum(0)+200*L.mean(0))/(len(ids)+200);stages[stage]=int(cost.argmin())
  rules.append([obj,stage,len(ids),float(W[stages[stage]]),float(W[fixed])])
 st=np.array([stages[g["tags"][0][1]] for g in T])
 candidates={"TEAM":np.zeros(len(T),dtype=int),"PLAYER":np.full(len(T),4),"FIXED50":np.full(len(T),2),"DEV_FIXED":np.full(len(T),fixed),"STAGE_SHRUNK":st,"CONDITIONAL":selected}
 for mode,idx in candidates.items():
  e=Lt[np.arange(len(T)),idx];results.append([obj,mode,len(T),float(e.mean()),float(W[idx].mean())])
  for dim in ["STAGE","GAP","ROTATION","COVERAGE","DISAGREE"]:
   tags=np.array([dict(g["tags"])[dim] for g in T])
   for t in sorted(set(tags)):
    ii=tags==t;cohorts.append([obj,mode,dim,t,int(ii.sum()),float(e[ii].mean()),float(W[idx[ii]].mean())])
  if mode in ["CONDITIONAL","STAGE_SHRUNK"]:
   delta=e-Lt[:,fixed];dates=collections.defaultdict(list)
   for g,d in zip(T,delta):dates[g["date"]].append(d)
   sums=np.array([sum(v) for v in dates.values()]);counts=np.array([len(v) for v in dates.values()]);ix=rng.integers(len(sums),size=(1000,len(sums)));boot=sums[ix].sum(1)/counts[ix].sum(1)
   CIs.append([obj,mode,"DEV_FIXED",float(delta.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975)),len(dates)])
 scaler=model.named_steps["standardscaler"];reg=model.named_steps["ridge"]
 coefs[obj]={"features":names,"center":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"weights":W.tolist(),"coefs":reg.coef_.tolist(),"intercepts":reg.intercept_.tolist(),"fixed":int(fixed),"threshold":threshold,"stage":stages}
 selections[obj]=selected
# Joint distribution comparison with DEV residuals only; no holdout feedback.
rng=np.random.default_rng(94002);dist=[]
for g in D:
 mu=pred(g,.5);g["resid"]=g["y"]-mu
pool=np.array([r for g in D for r in [g["resid"],g["resid"][::-1]]])
stats=collections.defaultdict(lambda:[0,0.,0.,0.,0.])
for g in T:
 mu=pred(g,.5);draw=pool[rng.integers(len(pool),size=1000)];ind=draw.copy();ind[:,1]=ind[rng.permutation(len(ind)),1]
 # Predeclared conditional residual pool by stage and absolute projected margin, shrunk toward global.
 stage=dict(g["tags"])["STAGE"];gap=abs(mu[0]-mu[1]);bin0=int(gap//5)
 sub=[h["resid"] for h in D if dict(h["tags"])["STAGE"]==stage and int(abs(pred(h,.5)[0]-pred(h,.5)[1])//5)==bin0]
 if len(sub)>=50:
  sp=np.array([r for a in sub for r in [a,a[::-1]]]);mask=rng.random(1000)<len(sub)/(len(sub)+200);cond=draw.copy();cond[mask]=sp[rng.integers(len(sp),size=mask.sum())]
 else:cond=draw
 for mode,z in [("JOINT_GLOBAL",draw),("INDEPENDENT",ind),("JOINT_CONDITIONAL",cond)]:
  sc=np.maximum(0,mu+z);d=sc[:,0]-sc[:,1];y=g["y"][0]-g["y"][1];w=float(np.mean(d>0)+.5*np.mean(d==0));b=float(np.mean(abs(d)>=25));a=stats[mode];a[0]+=1;a[1]+=(w-(y>0))**2;a[2]+=(b-(abs(y)>=25))**2;a[3]+=float(np.quantile(d,.1)<=y<=np.quantile(d,.9));a[4]+=float(np.quantile(sc.sum(1),.1)<=g["y"].sum()<=np.quantile(sc.sum(1),.9))
dist=[[k,v[0],*[a/v[0] for a in v[1:]]] for k,v in stats.items()]
(OUT/"summary.json").write_text(json.dumps({"dev_n":len(D),"hold_n":len(T),"scorecard":results,"cohorts":cohorts,"stage_rules":rules,"cluster_ci":CIs,"distribution":dist,"coefficients":coefs,"method":"CPI-1 same historical R092 TOP/PLAYER forecasts; fixed convex blend weight grid 0,.25,.5,.75,1; 2025 development weights and standardized ridge alpha500 excess loss, fixed threshold .1 points or .01 winner loss, stage shrink200, 2026 retrospective test. Prior-only coverage, stability and participation are proxies, not verified injury or rotation. No market. Compare conditional to best DEV global on matched games; 1000 date cluster bootstrap. Separate fixed .5 mean distribution; 2025 residuals symmetrized, conditional stage x projected margin bin shrink n/(n+200) min50. No production parity or promotion."},allow_nan=False))
print("CPI-1",len(D),len(T),results,dist,flush=True)
