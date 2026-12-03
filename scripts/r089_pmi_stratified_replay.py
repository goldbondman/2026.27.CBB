import pandas as pd, numpy as np, pathlib, json, io, requests, collections, math, hashlib
ROOT=pathlib.Path("data_recovery_r086"); OUT=pathlib.Path("r089_stratified_replay"); OUT.mkdir(exist_ok=True)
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
for year in [2025,2026]:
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
  boxes[k]={"p":pp,"v":v,"date":date.date().isoformat(),"o":sid(e["opponent_team_id"]),"pace":float(pace),"pts":float(e["team_score"]),"opppts":float(e["opponent_team_score"]),"conf":next((str(e[k]) for k in ["team_conference_name","team_conference","team_conference_id"] if k in e and pd.notna(e[k])),"UNKNOWN")}
 games=[]
 for (g,t),b in boxes.items():
  o=b["o"];other=boxes.get((g,o))
  if other and other["o"]==t and other["pts"]==b["opppts"] and t<o and other["date"]==b["date"]:
   pace=(b["pace"]+other["pace"])/2;b["pace"]=other["pace"]=pace;games.append((b["date"],g,t,o))
 games.sort()

 H=collections.defaultdict(list);rating=collections.defaultdict(lambda:1500.0)
 sums=collections.defaultdict(lambda:np.zeros(14));cnt=collections.defaultdict(lambda:np.zeros(14));gs=np.zeros(14);gn=np.zeros(14)
 cohorts={};gm={};sim={};resid=[];counts=collections.Counter();rng=np.random.default_rng(year)
 def snap(t):
  if len(H[t])<3 or gn[0]<10:return None
  glob=np.divide(gs,gn,out=np.zeros(14),where=gn>0)
  return (sums[t]+3*glob)/(cnt[t]+3)
 def stage(n):return "3-7" if n<8 else "8-15" if n<16 else "16+"
 def tier(v):return "LOW" if v<1400 else "MID" if v<1600 else "HIGH"
 def acc(d,key,b,a,y):
  if not all(np.isfinite([b,a,y])):return
  z=d.setdefault(key,[0,0.,0.]);z[0]+=1;z[1]+=abs(y-b);z[2]+=abs(y-a)
 def score_game(d,key,x,y):
  if not np.isfinite(x).all():return
  z=d.setdefault(key,[0,0.,0.,0.,0.,0.]);z[0]+=1;z[1]+=abs((x[0]-x[1])-(y[0]-y[1]));z[2]+=abs(x.sum()-y.sum());z[3]+=abs(x[0]-y[0])+abs(x[1]-y[1]);z[4]+=float((x[0]>x[1])==(y[0]>y[1])) if x[0]!=x[1] else .5;z[5]+=float(abs(x[0]-x[1])>=25)
 for date,group in __import__("itertools").groupby(games,key=lambda x:x[0]):
  day=list(group);pending=[];changes=collections.defaultdict(float);dayres=[]
  for _,g,t,o in day:
   out={};actual=np.array([boxes[(g,t)]["pts"],boxes[(g,o)]["pts"]]);e=1/(1+10**((rating[o]-rating[t])/400));w=float(actual[0]>actual[1]);changes[t]+=20*(w-e);changes[o]-=20*(w-e)
   for t1,o1 in [(t,o),(o,t)]:
    cur=boxes[(g,t1)];hist=H[t1];oh=H[o1];s=snap(o1)
    if len(hist)>=3 and len(oh)>=3:
     pace=np.mean([np.mean([x["pace"] for x in hist[-5:]]),np.mean([x["pace"] for x in oh[-5:]])])
     top=pace*(np.mean([x["pts"]/x["pace"] for x in hist[-3:]])+np.mean([x["opppts"]/x["pace"] for x in oh[-3:]]))/2
     out[t1]={"TOP":top}
     for w in (3,5,7):
      if len(hist)<w:continue
      L=hist[-w:];cover=s is not None and all(x["env"] is not None for x in L);prev=np.nanmean([x["env"] for x in L],axis=0) if cover else None
      ids=set().union(*(x["p"] for x in L));bteam=ateam=0.
      for pid in ids:
       pp=[(x["p"][pid],x["pace"]) for x in L if pid in x["p"]];v=agg([x[0] for x in pp])
       if v["mins"]<=0:continue
       mi=v["mins"]/w;base=rate(v,sum(a["mins"]*b for a,b in pp));delta=np.zeros(14)
       if cover:
        for k in range(14):
         if np.isfinite(s[k]) and np.isfinite(prev[k]):
          delta[k]=base[k]*(s[k]/prev[k]-1) if k<10 and prev[k]>0 else (s[k]-prev[k] if k>=10 else 0)
       scale=np.r_[np.full(10,pace/70),np.ones(4)];b=base*scale;a=clip(base+.5*delta)*scale
       bteam+=points(b,mi);ateam+=points(a,mi)
       act=cur["p"].get(pid)
       if w==3 and cover and len(pp)==w and mi>=10 and act and act["mins"]>=10:
        y=rate(act,act["mins"]*cur["pace"])*np.r_[np.full(10,cur["pace"]/70),np.ones(4)]
        tags=[("STAGE",stage(len(hist))),("OPP_ELO",tier(rating[o1])),("ROLE",role(v)),("CONFERENCE",cur["conf"]),("STAGE_X_TIER",stage(len(hist))+"|"+tier(rating[o1]))]
        for dim,tag in tags:
         for k,metric in enumerate(K):acc(cohorts,("PLAYER_L3",dim,tag,metric),b[k],a[k],y[k])
      out[t1]["BASE"+str(w)]=bteam;out[t1]["BOTH"+str(w)]=ateam
      if cover:
       for dim,tag in [("STAGE",stage(len(hist))),("OPP_ELO",tier(rating[o1])),("CONFERENCE",cur["conf"]),("STAGE_X_TIER",stage(len(hist))+"|"+tier(rating[o1]))]:
        acc(cohorts,("TEAM_L"+str(w),dim,tag,"PTS"),bteam,ateam,cur["pts"])
    allow=rate(cur["v"],cur["pace"]*200)*200/30;allow[10:]=rate(cur["v"],cur["pace"]*200)[10:]
    pending.append((t1,o1,{**cur,"env":s},allow))
   if len(out)!=2:continue
   for w in (3,5,7):
    if not all("BOTH"+str(w) in out[q] for q in (t,o)):continue
    top=np.array([out[q]["TOP"] for q in (t,o)]);base=np.array([out[q]["BASE"+str(w)] for q in (t,o)]);both=np.array([out[q]["BOTH"+str(w)] for q in (t,o)])
    models={"TOP":top,"PLAYER_BASE":base,"PLAYER_BOTH":both,"BLEND25":.75*top+.25*both,"BLEND50":.5*top+.5*both,"DELTA25":top+.25*(both-base),"DELTA50":top+.5*(both-base)}
    for name,x in models.items():score_game(gm,(w,name),x,actual)
    if w!=3:continue
    mu=models["BLEND25"]
    if len(resid)>=100:
     pool=np.array(resid[-1500:]);draw=pool[rng.integers(len(pool),size=1000)];ind=draw.copy();ind[:,1]=draw[rng.permutation(len(draw)),1]
     for nm,z in [("JOINT",draw),("INDEPENDENT",ind)]:
      sc=np.maximum(0,np.rint(mu+z));diff=sc[:,0]-sc[:,1];pw=np.mean(diff>0)+.5*np.mean(diff==0);pb=np.mean(np.abs(diff)>=25)
      v=sim.setdefault(nm,[0,0.,0.,0.,0.]);v[0]+=1;v[1]+=(pw-float(actual[0]>actual[1]))**2;v[2]+=(pb-float(abs(actual[0]-actual[1])>=25))**2;v[3]+=float(np.quantile(diff,.1)<=actual[0]-actual[1]<=np.quantile(diff,.9));v[4]+=float(np.quantile(sc.sum(axis=1),.1)<=actual.sum()<=np.quantile(sc.sum(axis=1),.9))
    # symmetrize paired residuals because team side ordering is lexical, not home/away.
    er=actual-mu;dayres.extend([er,er[::-1]])
  for t,o,b,a in pending:
   H[t].append(b);valid=np.isfinite(a);sums[o]+=np.nan_to_num(a);cnt[o]+=valid;gs+=np.nan_to_num(a);gn+=valid;counts["conference_known" if b["conf"]!="UNKNOWN" else "conference_unknown"]+=1
  for t,d in changes.items():rating[t]+=d
  resid.extend(dayres)
 qa.append({"year":year,"paired_games":len(games),"conference_counts":dict(counts),"espn_sha256":es_sha,"ncaa_sha256":nc_sha})
 results.extend([[year,*k,n,b/n,a/n] for k,(n,b,a) in cohorts.items()])
 team_results.extend([[year,*k,n,m/n,tot/n,ts/(2*n),win/n,bo/n] for k,(n,m,tot,ts,win,bo) in gm.items()])
 pos_results.extend([[year,k,n,bw/n,bb/n,cm/n,ct/n] for k,(n,bw,bb,cm,ct) in sim.items()])
 print(qa[-1],flush=True)
(OUT/"summary.json").write_text(json.dumps({"qa":qa,"cohorts":results,"game_models":team_results,"score_distribution":pos_results,"method":"Historical R086 cross-source paired regulation subset, not full D1-certified schedule. Date-blocked Elo K20 reset each year from 1500, fixed tiers <1400/1400-1599/1600+; stage by prior complete paired team games 3-7/8-15/16+. Conference only explicit dated ESPN team-box fields if available, otherwise UNKNOWN. L3 player diagnostic conditions on observed 10+ minutes, predicted pace and prior minutes for scoring. Both team-level volume and efficiency adjustment uses fixed .5 coefficient, no market. Top-down proxy prior three PPP/allowed PPP, same paired games as bottom-up; blends fixed, no exact champion. Joint score-distribution shadow draws 1000 paired empirical residuals from previous dates, max1500, versus independent shuffled marginals, not a possession simulation; no overtime; ties half. No production changes."},allow_nan=False))
