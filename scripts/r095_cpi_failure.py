import pandas as pd, numpy as np, pathlib, json, io, requests, collections, math, hashlib
ROOT=pathlib.Path("data_recovery_r086"); OUT=pathlib.Path("r095_cpi_failure"); OUT.mkdir(exist_ok=True)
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



from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import spearmanr
MODELS=["TEAM","PLAYER","SIM","BLEND75","BLEND50"]
PATHS=["RIM","MID","THREE","FT"]
rng=np.random.default_rng(95001)
def mar(x):return x[0]-x[1]
def sim_side(A,conv,N):
 v=np.maximum(0,np.r_[A[:3],A[3]/2,A[6]])
 if v.sum()<=0:return np.zeros(len(N))
 p=v/v.sum();left=N.copy();rem=1.;draw=[]
 for j in range(4):
  z=rng.binomial(left,np.clip(p[j]/max(rem,1e-9),0,1));draw.append(z);left-=z;rem-=p[j]
 made=[rng.binomial(draw[j],np.clip(conv[j],0,1)) for j in range(3)]
 ft=rng.binomial(2*draw[3],np.clip(conv[3],0,1))
 misses=sum(draw[:3])-sum(made);reb=rng.binomial(misses,np.clip(A[4]/max(1,sum(A[:3]*(1-conv[:3]))),0,.6))
 return 2*made[0]+2*made[1]+3*made[2]+ft+2*rng.binomial(reb,np.clip(conv[0],0,1))
def compilegames(year):
 sides=collections.defaultdict(list)
 for g in allgames[year]:
  Z=g["rows"];b=p200(np.array([z["mean"] for z in Z]));r=p200(np.array([.5*z["recent"]+.5*z["last"] for z in Z]))
  if b is None or r is None:continue
  P=np.array([z["base"] for z in Z]);adj=P.copy()
  for i,z in enumerate(Z):
   adj[i,:10]=np.maximum(0,P[i,:10]*(1+.5*z["rel"][:10]));adj[i,10:]=np.clip(P[i,10:]+.5*z["rel"][10:],0,1)
  scale=g["pace"]/70
  def paths(M,X):return sum((score(a)*mi/30*scale for a,mi in zip(X,M)),start=np.zeros(4))
  B=paths(b,P);A=paths(b,adj);R=paths(r,adj)
  vol=np.sum(adj*b[:,None],axis=0)/30*scale;make=A/np.array([2,2,3,1]);conv=np.divide(make,vol[:4],out=np.array([.55,.38,.33,.72]),where=vol[:4]>0)
  stability=sum(min(z["mean"],z["last"]) for z in Z)/200
  support=sum(z["mean"]*z["n"]/z["w"] for z in Z)/200
  variability=sum(z["mean"]*z["sd"] for z in Z)/200
  concentration=max(z["mean"]*z["arch"][-1] for z in Z)/max(.001,sum(z["mean"]*z["arch"][-1] for z in Z))
  sides[g["gid"]].append(dict(team=g["team"],date=g["date"],top=g["top"],base=B,player=A,recent=R,n=g["n"],elo=g["elo"],pace=g["pace"],stab=stability,support=support,variability=variability,conc=concentration,coverage=g["env_coverage"],actual=g["actual"],vol=vol,conv=conv,conf=g["conf"]))
 out=[]
 for gid,ss in sides.items():
  if len(ss)!=2:continue
  a,b=sorted(ss,key=lambda s:s["team"]);top=np.array([a["top"],b["top"]]);base=np.array([a["base"].sum(),b["base"].sum()]);pl=np.array([a["player"].sum(),b["player"].sum()]);recent=np.array([a["recent"].sum(),b["recent"].sum()]);y=np.array([a["actual"],b["actual"]])
  N=np.clip(np.rint(rng.normal((a["pace"]+b["pace"])/2,4,256)),45,95).astype(int);sx=sim_side(a["vol"],a["conv"],N);sy=sim_side(b["vol"],b["conv"],N);sim=np.array([sx.mean(),sy.mean()])
  preds=np.array([top,pl,sim,.25*top+.75*pl,.5*top+.5*pl])
  orientation=1 if mar(top)>=0 else -1
  # Algebraic decomposition: player minus team = base minus team plus four adjusted scoring paths.
  parts=np.r_[(mar(base)-mar(top))*orientation,(a["player"]-a["base"]-b["player"]+b["base"])*orientation]
  assert abs(parts.sum()-(mar(pl)-mar(top))*orientation)<1e-7
  x=[min(a["n"],b["n"],30),abs(a["elo"]),min(a["stab"],b["stab"]),min(a["support"],b["support"]),max(a["variability"],b["variability"]),max(a["conc"],b["conc"]),min(a["coverage"],b["coverage"]),abs(mar(pl)-mar(top)),abs(pl.sum()-top.sum()),abs(mar(top)),abs(mar(pl)),(a["pace"]+b["pace"])/2,abs(mar(recent)-mar(pl)),abs(mar(sim)-mar(pl)),abs(sim.sum()-pl.sum()),*parts,*(a["player"]-b["player"])*orientation,abs(a["vol"][6]-b["vol"][6]),abs(a["vol"][4]-b["vol"][4]),abs(a["vol"][5]-b["vol"][5])]
  out.append(dict(gid=gid,date=a["date"],teams=[a["team"],b["team"]],x=x,preds=preds,y=y,parts=parts,orientation=orientation,base=base,paths=np.array([a["player"],b["player"]]),basepaths=np.array([a["base"],b["base"]]),simwin=float(np.mean(sx>sy)+.5*np.mean(sx==sy)),simblow=float(np.mean(abs(sx-sy)>=25)),conf=[a["conf"],b["conf"]]))
 return sorted(out,key=lambda g:(g["date"],g["gid"]))
D=compilegames(2025);T=compilegames(2026)
assert len(D)==3492 and len(T)==4229
NAMES=["PRIOR_COUNT","ELO_GAP","ROTATION_OVERLAP","PARTICIPATION_SUPPORT","MINUTE_VARIABILITY","USAGE_CONCENTRATION","ENV_COVERAGE","MARGIN_DISAGREE","TOTAL_DISAGREE","TEAM_MARGIN_ABS","PLAYER_MARGIN_ABS","PACE","RECENCY_DELTA","SIM_MARGIN_DISAGREE","SIM_TOTAL_DISAGREE","BASE_TEAM_DELTA","RIM_DELTA","MID_DELTA","THREE_DELTA","FT_DELTA","RIM_MARGIN","MID_MARGIN","THREE_MARGIN","FT_MARGIN","TOV_GAP","ORB_GAP","AST_GAP"]
def outcomes(G):
 P=np.array([g["preds"] for g in G]);Y=np.array([g["y"] for g in G]);M=P[:,:,0]-P[:,:,1];YM=Y[:,0]-Y[:,1];TT=P.sum(2);YT=Y.sum(1)
 return {"margin":np.abs(M-YM[:,None]),"total":np.abs(TT-YT[:,None]),"score":np.abs(P-Y[:,None,:]).mean(2),"winner":np.where(M==0,.5,(np.sign(M)!=np.sign(YM[:,None])).astype(float)),"signed":(M-YM[:,None])*np.array([g["orientation"] for g in G])[:,None]}
LD=outcomes(D);LT=outcomes(T)
# Team reliability is updated only after all forecasts on a date; reset each season.
def reliability(G,L):
 H=collections.defaultdict(list);global_hist=[];features=[];profiles={}
 for date,grp in itertools.groupby(range(len(G)),key=lambda i:G[i]["date"]):
  idx=list(grp)
  for i in idx:
   hist=[H[t] for t in G[i]["teams"]]
   prior=np.mean(global_hist,axis=0) if global_hist else np.tile(np.array([10.,14.,.35])[:,None],(1,len(MODELS)))
   def shr(h):
    hh=h[-10:];return (np.sum(hh,axis=0)+5*prior)/(len(hh)+5) if hh else prior
   a,b=map(shr,hist);features.append(np.r_[min(len(h) for h in hist),((a+b)/2).ravel()])
  for i in idx:
   v=np.array([L["margin"][i],L["total"][i],L["winner"][i]])
   for t in G[i]["teams"]:H[t].append(v)
   global_hist.append(v)
 prior=np.mean(global_hist,axis=0)
 for t,h in H.items():
  if len(h)>=5:
   z=(np.sum(h[-10:],axis=0)+5*prior)/(min(len(h),10)+5);profiles[t]=[len(h),*z[0].tolist(),*z[1].tolist(),*z[2].tolist()]
 return np.array(features),profiles
RD,pd0=reliability(D,LD);RT,pt0=reliability(T,LT)
X=np.array([g["x"] for g in D]);Xt=np.array([g["x"] for g in T]);XA=np.c_[X,RD];XAt=np.c_[Xt,RT]
assert X.shape[1]==len(NAMES) and len(RD)==len(D)
# Development-only comparable-neighbor index. Match on prior features, not outcomes or identities.
scale=StandardScaler().fit(X);nn=NearestNeighbors(n_neighbors=100).fit(scale.transform(X));dist,idx=nn.kneighbors(scale.transform(Xt))
nearw=1/(1+dist);nearw/=nearw.sum(1)[:,None]
# Predict loss by candidate and objective; compare all against the best development-fixed candidate.
result=[];risks=[];ci=[];cohorts=[];ablation=[];calibration=[];teamcompare=[];case_rows=[];signed=[];coefficients={}
rngb=np.random.default_rng(95002)
def boot(d):
 groups=collections.defaultdict(list)
 for g,v in zip(T,d):groups[g["date"]].append(float(v))
 sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()]);ii=rngb.integers(len(sums),size=(1000,len(sums)));z=sums[ii].sum(1)/counts[ii].sum(1)
 return [float(d.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975)),len(groups)]
def mae(x,y):return float(np.mean(abs(x-y)))
def corr(x,y):
 v=spearmanr(x,y).statistic
 return float(v) if np.isfinite(v) else 0.
def fit(X0,y):return make_pipeline(StandardScaler(),Ridge(alpha=500)).fit(X0,y)
def summarize_risk(obj,nm,pr,truth):
 for j,m in enumerate(MODELS):
  risks.append([obj,nm,m,len(T),mae(pr[:,j],truth[:,j]),corr(pr[:,j],truth[:,j]),float(pr[:,j].mean()),float(truth[:,j].mean())])
def choose(pr,fixed,obj):
 j=np.argmin(pr,axis=1);thr=.10 if obj!="winner" else .01
 return np.where(pr[np.arange(len(T)),j]<pr[:,fixed]-thr,j,fixed)
selection={}
for obj in ["margin","total","score","winner"]:
 Y=LD[obj];Yt=LT[obj];fixed=int(Y.mean(0).argmin());glob=np.tile(Y.mean(0),(len(T),1))
 # Ablation distinguishes count-only, maturity-only, all features, team reliability and nonlinear model.
 features={"COUNT":([0],X,Xt),"MATURITY":([2,3,4,5,6],X,Xt),"COUNT_MATURITY":([0,2,3,4,5,6],X,Xt),"ALL":(list(range(X.shape[1])),X,Xt),"ALL_TEAM":(list(range(XA.shape[1])),XA,XAt)}
 preds={"GLOBAL":glob}
 for nm,(cols,A,B) in features.items():
  mod=fit(A[:,cols],Y);preds[nm]=np.maximum(0,mod.predict(B[:,cols]))
 preds["NEIGHBOR"]=np.einsum("nk,nkm->nm",nearw,Y[idx])
 rf=RandomForestRegressor(n_estimators=120,max_depth=4,min_samples_leaf=70,max_features=.7,random_state=95,n_jobs=2).fit(XA,Y)
 preds["FOREST"]=np.maximum(0,rf.predict(XAt))
 # team-specific rolling error only on matching target; score omitted from profile history.
 if obj in ["margin","total","winner"]:
  k={"margin":0,"total":1,"winner":2}[obj];preds["TEAM_PRIOR"]=RT[:,1+k*5:1+(k+1)*5]
 for nm,pr in preds.items():
  if obj=="winner":pr=np.clip(pr,0,1)
  summarize_risk(obj,nm,pr,Yt)
  j=choose(pr,fixed,obj)
  e=Yt[np.arange(len(T)),j]
  result.append([obj,nm,MODELS[fixed],len(T),float(Yt[:,fixed].mean()),float(e.mean()),int((j!=fixed).sum()),*[int((j==k).sum()) for k in range(5)]])
  if nm!="GLOBAL":ci.append([obj,nm,*boot(e-Yt[:,fixed])])
  if nm=="ALL_TEAM":selection[obj]=j
  if nm in ("ALL","ALL_TEAM","FOREST","NEIGHBOR"):
   for tag,mask in [("HIGH_DISAGREE",Xt[:,7]>=6),("LOW_DISAGREE",Xt[:,7]<6),("EARLY",Xt[:,0]<8),("LATE",Xt[:,0]>=16),("EXTREME_ELO",Xt[:,1]>=150),("VARIABLE_ROTATION",Xt[:,2]<.85),("PARTIAL_ENV",Xt[:,6]<.999)]:
    if mask.any():cohorts.append([obj,nm,tag,int(mask.sum()),float(Yt[mask,fixed].mean()),float(e[mask].mean())])
 if obj=="margin":
  for nm in ("COUNT","MATURITY","COUNT_MATURITY","ALL","ALL_TEAM"):
   for m in range(5):ablation.append([nm,MODELS[m],len(T),mae(glob[:,m],Yt[:,m]),mae(preds[nm][:,m],Yt[:,m]),corr(preds[nm][:,m],Yt[:,m])])
 # Directional residual: favorite-oriented signed error, separate from absolute-risk estimate.
 if obj=="margin":
  for nm,A,B in [("GLOBAL",None,None),("ALL",X,Xt),("ALL_TEAM",XA,XAt)]:
   pr=np.tile(LD["signed"].mean(0),(len(T),1)) if A is None else fit(A,LD["signed"]).predict(B)
   for m in range(5):signed.append([nm,MODELS[m],len(T),mae(pr[:,m],LT["signed"][:,m]),float(pr[:,m].mean()),float(LT["signed"][:,m].mean()),corr(pr[:,m],LT["signed"][:,m])])
# Model disagreement attribution; shares based on absolute contributions, signed decomposition exactly reconciles.
attrib=[]
for cohort,mask in [("ALL",np.ones(len(T),bool)),("HIGH",Xt[:,7]>=6),("LOW",Xt[:,7]<6)]:
 P=np.array([g["parts"] for g in T])[mask];den=np.abs(P).sum()
 for j,name in enumerate(["BASE_MINUS_TEAM"]+PATHS):attrib.append([cohort,name,int(mask.sum()),float(np.mean(abs(P[:,j]))),float(np.abs(P[:,j]).sum()/den),float(P[:,j].mean())])
# One-path ablation. Test adjusting each path alone and removing each path from full model.
pathrows=[]
for j,name in enumerate(PATHS):
 for cohort,mask in [("ALL",np.ones(len(T),bool)),("HIGH",Xt[:,7]>=6)]:
  base=np.array([g["base"] for g in T])[mask];p=np.array([g["preds"][1] for g in T])[mask];d=np.array([g["paths"][:,j]-g["basepaths"][:,j] for g in T])[mask];y=np.array([g["y"] for g in T])[mask]
  for nm,x in [("BASE",base),("ONLY_PATH",base+d),("FULL",p),("REMOVE_PATH",p-d)]:
   pathrows.append([cohort,name,nm,int(mask.sum()),float(np.mean(abs((x[:,0]-x[:,1])-(y[:,0]-y[:,1])))),float(np.mean(abs(x.sum(1)-y.sum(1))))])
# Player-favored team fails to win, and favorable player delta doesn't realize. Outcome-only label, pregame features.
def failure_labels(G,L):
 M=np.array([mar(g["preds"][1]) for g in G]);A=np.array([mar(g["y"]) for g in G]);B=np.array([mar(g["preds"][0]) for g in G])
 return {"PLAYER_FAV_5_LOSES":(M*A<0).astype(int),"PLAYER_OVERSTATEMENT_8":((M-A)*np.sign(M)>=8).astype(int),"ALL3_MARGIN_MISS_10":(np.min(L["margin"][:,:3],axis=1)>=10).astype(int),"ALL3_WRONG_WINNER":(np.min(L["winner"][:,:3],axis=1)==1).astype(int),"BLEND_MARGIN_WITHIN5":(L["margin"][:,3]<=5).astype(int),"BLEND_TOTAL_WITHIN8":(L["total"][:,4]<=8).astype(int),"BLEND_WINNER_CORRECT":(L["winner"][:,3]==0).astype(int),"ACTUAL_BLOWOUT25":(abs(A)>=25).astype(int)}
fd=failure_labels(D,LD);ft=failure_labels(T,LT);events=[];event_bins=[];event_cohorts=[];event_models={}
for nm,y in fd.items():
 yd=y;yt=ft[nm];id0=np.ones(len(D),bool);it0=np.ones(len(T),bool)
 if nm=="PLAYER_FAV_5_LOSES":id0=X[:,10]>=5;it0=Xt[:,10]>=5
 if len(set(yd[id0]))<2 or len(set(yt[it0]))<2:continue
 model=make_pipeline(StandardScaler(),LogisticRegression(C=.03,max_iter=500)).fit(XA[id0],yd[id0]);pr=model.predict_proba(XAt[it0])[:,1];truth=yt[it0];base=float(yd[id0].mean());ids=np.where(it0)[0]
 events.append([nm,int(it0.sum()),float(truth.mean()),base,float(np.mean((base-truth)**2)),float(np.mean((pr-truth)**2)),float(roc_auc_score(truth,pr))])
 event_models[nm]=(ids,pr)
 for k in range(5):
  mask=(pr>=k/5)&(pr<(k+1)/5 if k<4 else pr<=1)
  if mask.any():event_bins.append([nm,k/5,(k+1)/5,int(mask.sum()),float(pr[mask].mean()),float(truth[mask].mean())])
 for tag,mask in [("HIGH_DISAGREE",Xt[ids,7]>=6),("LOW_DISAGREE",Xt[ids,7]<6),("HIGH_DEPENDENCY",Xt[ids,5]>=.22),("VARIABLE_ROTATION",Xt[ids,2]<.85),("EXTREME_ELO",Xt[ids,1]>=150)]:
  if mask.any():event_cohorts.append([nm,tag,int(mask.sum()),float(truth[mask].mean()),float(pr[mask].mean())])
# Empirical confidence intervals: fixed DEV global vs conditional scale fit on first 70% dev dates,
# calibrate normalized residual on remaining dev dates, evaluate unchanged on holdout.
dates=sorted(set(g["date"] for g in D));cut=dates[int(len(dates)*.7)];train=np.array([g["date"]<cut for g in D]);cal=~train
interval=[]
for obj,m in [("margin",3),("total",4)]:
 yd=LD[obj][:,m];yt=LT[obj][:,m]
 mod=fit(XA[train],yd[train]);a=np.maximum(1,mod.predict(XA[cal]));b=np.maximum(1,mod.predict(XAt));q0=np.quantile(yd[cal],.8);q1=np.quantile(yd[cal]/a,.8)
 for nm,h in [("GLOBAL",np.full(len(T),q0)),("CONDITIONAL",q1*b)]:
  interval.append([obj,nm,len(T),float(np.mean(yt<=h)),float(h.mean()),int(cal.sum()),cut])
# Team-season profiles only (post-season descriptive, never treated as pregame future data).
teamrows=[[year,t,*v] for year,p in [(2025,pd0),(2026,pt0)] for t,v in p.items()]
# Persist per-game evidence to reproduce comparisons; include outcomes separately labeled retrospective.
for i,g in enumerate(T):
 row={"gid":g["gid"],"date":g["date"],"teams":g["teams"],"features":g["x"],"preds":g["preds"].tolist(),"actual_retrospective":g["y"].tolist(),"loss_margin":LT["margin"][i].tolist(),"selected":{o:MODELS[int(a[i])] for o,a in selection.items()}}
 case_rows.append(row)
summary={"dev_n":len(D),"hold_n":len(T),"features":NAMES,"models":MODELS,"coverage":coverage,"selection":result,"risk":risks,"ci":ci,"subgroups":cohorts,"maturity":ablation,"signed":signed,"attribution":attrib,"path_ablation":pathrows,"event_risk":events,"event_calibration":event_bins,"event_cohorts":event_cohorts,"intervals":interval,"team_profiles":teamrows,"method":"R095 CPI-2. Same R094 strict paired regulation subset 3492 DEV /4229 HOLD, prior UTC date cutoff, source vintage and D1 membership not certified, no market. TEAM and PLAYER exact R094 proxy definitions; SIM new static box-event proxy with 256 shared tempo trials, not production or actual PBP. BLEND75/50 fixed. Fit DEV only, prior-date team rolling profiles reset per year, shrink five global prior games, KNN100 from DEV, ridge500, random forest depth4 leaf70, .1 point or .01 winner selection threshold. Signed residual oriented toward TEAM favorite; tie lexical. Stage/maturity ablations; path arithmetic decomposes model difference but not causal proof; single-path ablations overlapping and uncorrected. Logistic event risks, actual outcomes only labels; 70/30 chronological DEV interval calibration; 1000 date cluster bootstrap. Holdout reused; no exact champion parity. No changes to production. Team profiles final-season descriptive, rolling features prior-only."}
(OUT/"summary.json").write_text(json.dumps(summary,allow_nan=False));(OUT/"hold_cases.json").write_text(json.dumps(case_rows,allow_nan=False))
print("CPI-2 COMPLETE",len(D),len(T),result,events,interval,flush=True)
