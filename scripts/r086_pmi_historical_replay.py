import pandas as pd, numpy as np, pathlib, json, io, requests, collections, math, hashlib
ROOT=pathlib.Path("data_recovery_r086"); OUT=pathlib.Path("r086_historical_replay"); OUT.mkdir(exist_ok=True)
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
  boxes[k]={"p":pp,"v":v,"date":date.date().isoformat(),"o":sid(e["opponent_team_id"]),"pace":float(pace),"pts":float(e["team_score"]),"opppts":float(e["opponent_team_score"])}
 games=[]
 for (g,t),b in boxes.items():
  o=b["o"];other=boxes.get((g,o))
  if other and other["o"]==t and other["pts"]==b["opppts"] and t<o and other["date"]==b["date"]:
   pace=(b["pace"]+other["pace"])/2;b["pace"]=other["pace"]=pace;games.append((b["date"],g,t,o))
 games.sort()
 H=collections.defaultdict(list);A=collections.defaultdict(list);G=[];R=collections.defaultdict(list)
 mres={};tres={};rres={};num=collections.Counter()
 def snap(t):
  a=A[t]
  if len(a)<3 or len(G)<10:return None
  own=np.array(a);glob=np.array(G)
  return (np.nansum(own,axis=0)+3*np.nanmean(glob,axis=0))/(np.sum(np.isfinite(own),axis=0)+3)
 def rsnap(t):
  a=R[t];out={}
  for tag in ["ALL","CREATOR","SPACER","RIM","OREB","BALANCED","LOW_USE","POS_G","POS_F","POS_C"]:
   rows=[x for x in a if tag=="ALL" or tag in x[1]]
   if len(rows)<8 or len({x[0] for x in rows})<3:continue
   z=np.array([x[2] for x in rows]);n=np.sum(np.isfinite(z),axis=0);d=np.nansum(z,axis=0)/(n+15);d[n<8]=np.nan;out[tag]=d
  return out
 for date,group in __import__("itertools").groupby(games,key=lambda x:x[0]):
  day=list(group);pending=[];ap=[];rp=[]
  for _,g,t,o in day:
   for t,o in [(t,o),(o,t)]:
    cur=boxes[(g,t)];hist=H[t];oh=H[o];s=snap(o);rs=rsnap(o)
    pace=np.mean([np.mean([x["pace"] for x in hist[-5:]]),np.mean([x["pace"] for x in oh[-5:]])]) if hist and oh else np.nan
    for w in [3,5,7,"SEASON"]:
     L=hist if w=="SEASON" else hist[-w:]
     if len(L)<(3 if w=="SEASON" else w) or not np.isfinite(pace):continue
     ids=set().union(*(x["p"] for x in L));cover=s is not None and all(x["env"] is not None for x in L)
     prev=np.nanmean(np.array([x["env"] for x in L]),axis=0) if cover else None
     ts=collections.defaultdict(float)
     for pid in ids:
      pp=[(x["p"][pid],x["pace"]) for x in L if pid in x["p"]];v=agg([x[0] for x in pp])
      if v["mins"]<=0:continue
      mi=v["mins"]/len(L);base=rate(v,sum(a["mins"]*b for a,b in pp));scale=np.r_[np.full(10,pace/70),np.ones(4)];b=base*scale
      delta=np.zeros(14)
      if cover:
       for k in range(14):
        if np.isfinite(s[k]) and np.isfinite(prev[k]):
         delta[k]=base[k]*(s[k]/prev[k]-1) if k<10 and prev[k]>0 else (s[k]-prev[k] if k>=10 else 0)
      dvol=delta.copy();dvol[10:]=0;deff=delta.copy();deff[:10]=0
      pred={"BASE":b,"VOLUME":clip(base+.5*dvol)*scale,"EFF":clip(base+.5*deff)*scale,"BOTH":clip(base+.5*delta)*scale}
      for name,z in pred.items():ts[name]+=points(z,mi)
      a=cur["p"].get(pid)
      if len(pp)==len(L) and mi>=10 and a and a["mins"]>=10:
       actual=rate(a,a["mins"]*cur["pace"])*np.r_[np.full(10,cur["pace"]/70),np.ones(4)]
       if cover:
        for name,z in pred.items():
         for k,mech in enumerate(K):accumulate(mres,(w,mech,name),actual[k],z[k])
       if w==3:
        rn=role(v);position=pp[-1][0]["pos"];tags=[rn,"POS_"+position]
        for tag in tags:
         q=rs.get(tag);past=[x["rs"].get(tag) for x in L]
         if q is not None:
          for k,mech in enumerate(K):
           if np.isfinite(q[k]):
            accumulate(rres,(tag,mech,"BASE"),actual[k],b[k]);accumulate(rres,(tag,mech,"DIRECT"),actual[k],clip(base+.5*q)[k]*scale[k])
            if all(x is not None and np.isfinite(x[k]) for x in past):
             z=base.copy();z[k]+=.5*(q[k]-np.mean([x[k] for x in past]))
             accumulate(rres,(tag,mech,"REL_BASE"),actual[k],b[k]);accumulate(rres,(tag,mech,"REL"),actual[k],clip(z)[k]*scale[k])
        res=rate(a,a["mins"]*cur["pace"])-base;rp.append((o,g,tags,res));num["role_residual"]+=1
     for name,z in ts.items():
      accumulate(tres,(w,"ALL",name),cur["pts"],z)
      if cover:accumulate(tres,(w,"COVERED",name),cur["pts"],z)
     num["targets_"+str(w)]+=1
     if cover:num["covered_"+str(w)]+=1
    v=cur["v"];allow=rate(v,cur["pace"]*200)*200/30
    # shooting percentages must not be scaled
    allow[10:]=rate(v,cur["pace"]*200)[10:]
    ap.append((o,allow));pending.append((t,{**cur,"env":s,"rs":rs}))
  for t,x in pending:H[t].append(x)
  for o,x in ap:A[o].append(x);G.append(x)
  for o,g,tags,res in rp:R[o].append((g,tags,res))
 qa.append({"season":year,"strict_player_rows":len(p),"complete_team_boxes":len(boxes),"paired_regulation_games":len(games),"rejected_team_boxes":rejected,"roster_joined_rows":posmatch,"player_rows_checked":plcount,"counts":dict(num),"espn_sha256":es_sha,"ncaa_sha256":nc_sha,"eligibility":"cross-source paired team scores, regulation player minutes; D1 membership not independently certified"})
 for k,(n,e) in mres.items():results.append([year,*k,n,e/n])
 for k,(n,e) in tres.items():team_results.append([year,*k,n,e/n])
 for k,(n,e) in rres.items():pos_results.append([year,*k,n,e/n])
 print(qa[-1],flush=True)
(OUT/"summary.json").write_text(json.dumps({"qa":qa,"team":team_results,"mechanisms":results,"role_position":pos_results,"method":"Chronological prior-date only. Cross-source scores and reciprocal opponent ids, exact player score, regulation minutes. L3/5/7/season of complete paired history, not all calendar games; pace-normalized player rates and team allowed counts, 3 pseudo games shrink, fixed .5 relative. Position exact season NCAA team/player roster join; role defined prior games. Compare direct and strict relative residual, all prior snapshots required. Unknown publication vintage; no market."},allow_nan=False))
