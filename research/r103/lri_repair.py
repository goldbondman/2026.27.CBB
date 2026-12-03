"""LRI R103: event-clock repair, independent validation, zero-weight research."""
import pathlib,json,hashlib,re,unicodedata,concurrent.futures,collections
import numpy as np,pandas as pd,requests
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
P=pathlib.Path("r102_input"); O=pathlib.Path("r103_output");O.mkdir(exist_ok=True)
if not (P/"manifest.json").exists():P=P/"r102_output"
S=[2025,2026,2027]; slots=[f"{s}_{i}" for s in ["home","away"] for i in range(1,6)]
ids=[x+"_player_id" for x in slots]
def norm(x):return "".join(c for c in unicodedata.normalize("NFKD",str(x)).casefold() if c.isalnum())
def valid(x):return len(x)==5 and all(v and v not in ("nan","none","na","unknown") for v in x) and len(set(x))==5
def name(x):return norm(x) if pd.notna(x) else ""
def seed(x):return hashlib.sha256(("R103:"+str(x)).encode()).hexdigest()
def clock(x):
    try:
        a,b=str(x).split(":");return float(a)*60+float(b)
    except:return np.nan
def snapshot(r,j):return tuple(sorted(name(getattr(r,k)) for k in slots[j*5:j*5+5]))
def summarize(a):
    return {str(k):int(v) for k,v in a.items()}
def jprint(tag,x):print(tag,json.dumps(x,default=str),flush=True)
# First/last event snapshots are provider estimates, not independent lineup truth.
def reconstruct(g):
    out=[];diag=collections.Counter(); per=[]
    names_by_id=collections.defaultdict(set)
    for row in g.itertuples(index=False):
        for n,k in zip(slots,ids):
            v=getattr(row,k,None)
            if pd.notna(v) and pd.notna(getattr(row,n)):names_by_id[str(v)].add(name(getattr(row,n)))
    for period,d in g.groupby("period",sort=False):
        if period not in (1,2):return None,None
        rs=list(d.itertuples(index=False))
        if not rs:return None,None
        clocks=np.array([clock(r.clock) for r in rs])
        if np.any(~np.isfinite(clocks)) or np.any(np.diff(clocks)>1e-6) or min(clocks)<0 or max(clocks)>1200:return None,None
        sn=[[snapshot(r,j) for j in range(2)] for r in rs]
        if not all(valid(z) for pair in sn for z in pair):return None,None
        # Raw substitutions must explain every within-period snapshot change, at same clock.
        sub=np.array([bool(re.search(r"substitut|enters the game|leaves the game|checks (?:in|out)|sub in|sub out",str(r.event_type)+" "+str(r.event_description),re.I)) for r in rs])
        subcl=set(clocks[sub]);diag["sub_events"]+=int(sub.sum())
        for k in range(1,len(rs)):
            if sn[k]!=sn[k-1]:
                diag["snapshot_changes"]+=1
                if clocks[k] in subcl or clocks[k-1] in subcl:diag["changes_sub_clock"]+=1
                else:diag["unexplained_changes"]+=1
        # Group same-clock events; previous clock's terminal lineup occupies the subsequent interval.
        # Alternative next-clock first snapshot only to diagnose attribution sensitivity.
        cuts=np.r_[0,np.flatnonzero(np.diff(clocks)!=0)+1,len(rs)]
        prev=1200.;prevline=sn[0];prevscore=[int(rs[0].home_score),int(rs[0].away_score)]
        for k in range(len(cuts)-1):
            a,b=cuts[k:k+2];c=clocks[a];dur=prev-c
            if dur>0:
                out.append((period,prev,c,dur,prevline,sn[a],prevscore))
            prev=c;prevline=sn[b-1];prevscore=[int(rs[b-1].home_score),int(rs[b-1].away_score)]
        if prev>0:out.append((period,prev,0,prev,prevline,prevline,prevscore))
        per.append((period,sn[0],sn[-1],float(clocks[0]),float(clocks[-1])))
    if len(per)!=2:return None,None
    minutes=[collections.defaultdict(float) for _ in range(4)]
    for p,a,b,d,left,right,sc in out:
        for j in range(2):
            for n in left[j]:minutes[j][n]+=d/60
            for n in right[j]:minutes[j+2][n]+=d/60
    diag["intervals"]=len(out);diag["seconds"]=sum(x[3] for x in out)
    return dict(intervals=out,mins=minutes,diag=diag,periods=per,ids=names_by_id),None
def get_espn(item):
    y,cid,gid,ht,at,hp,ap=item
    try:
        r=requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary",params={"event":gid},timeout=(10,25));r.raise_for_status();o=r.json()
        sc={int(x["id"]):int(x["score"]) for x in o["header"]["competitions"][0]["competitors"]}
        teams=[]
        for tid in [ht,at]:
            t=next(x for x in o["boxscore"]["players"] if int(x["team"]["id"])==tid)
            players={}
            for s in t["statistics"]:
                if "MIN" not in s["labels"]:continue
                k=s["labels"].index("MIN")
                for p in s["athletes"]:
                    v=p.get("stats",[])
                    if len(v)<=k or v[k] in ("--","",None):continue
                    z=str(v[k]);m=float(z.split(":")[0])+float(z.split(":")[1])/60 if ":" in z else float(z)
                    n=norm(p["athlete"]["displayName"])
                    if n in players:raise ValueError("duplicate normalized player name")
                    players[n]=(m,str(p["athlete"]["id"]),bool(p.get("starter",False)))
            teams.append(players)
        return item,sc.get(ht)==hp and sc.get(at)==ap,teams,None
    except Exception as e:return item,False,None,str(e)
def compare(recon,teams,j):
    errs=[];missing=0;starts=0;cross=[]
    for side in range(2):
        ours=recon["mins"][side+2*j];oracle=teams[side];oo={n:v for n,v in oracle.items() if v[0]>0}
        missing+=len(set(ours)^set(oo))
        errs.extend(abs(ours[n]-oo[n][0]) for n in set(ours)&set(oo))
        starter={n for n,v in oracle.items() if v[2]}
        starts+=int(len(starter)==5 and set(recon["periods"][0][1][side])==starter)
        for pid,nms in recon["ids"].items():
            if len(nms)==1:
                n=next(iter(nms))
                if n in oracle and n in ours:cross.append((side,pid,oracle[n][1],n))
    return dict(matched=len(errs),missing=missing,mae=float(np.mean(errs)) if errs else None,maxerr=max(errs) if errs else None,minutes_pass=bool(errs and missing==0 and max(errs)<=1.01),starter_teams=starts,cross=cross)
audit=[];ind=[];cross=[];summ=[];intervals=[];game_features=[];event_examples=[]
for y in S:
    p=P/"raw"/f"ncaa_mbb_pbp_{y}.parquet"
    fields=["contest_id","game_date","home","away","period","clock","home_score","away_score","event_type","event_description","player_1","player_2","espn_game_id","home_espn_team_id","away_espn_team_id"]+slots+ids
    e=pd.read_parquet(p,columns=fields);e.contest_id=e.contest_id.astype(str)
    a=pd.read_csv(P/f"audit_{y}.csv",dtype={"contest_id":str})
    eligible=a[a.regulation.eq(True)&a.pbp_match.eq(True)]
    elig=set(eligible.contest_id);am=eligible.set_index("contest_id")
    st=pd.read_parquet(P/"raw"/f"ncaa_mbb_matchup_stints_{y}.parquet",columns=["contest_id","start_seconds","end_seconds","duration_seconds"]+slots)
    st.contest_id=st.contest_id.astype(str)
    stmap=st.groupby("contest_id").duration_seconds.sum().to_dict()
    # Count missing time attributable to clock gaps between provider stints.
    ss=st.sort_values(["contest_id","start_seconds","end_seconds"]);ss["gap"]=ss.start_seconds-ss.groupby("contest_id").end_seconds.shift().fillna(0)
    gap=ss.groupby("contest_id").gap.sum();tail=2400-ss.groupby("contest_id").end_seconds.max()
    gap_qa=pd.DataFrame({"gap":gap,"tail":tail,"stint":pd.Series(stmap)}).loc[lambda x:x.index.isin(elig)]
    gap_qa["delta"]=2400-gap_qa.stint
    jprint("GAP",dict(season=y,n=len(gap_qa),median_missing=float(gap_qa.delta.median()),median_internal_gap=float(gap_qa.gap.median()),median_tail=float(gap_qa['tail'].median()),identity_pass=int(np.isclose(gap_qa.delta,gap_qa.gap+gap_qa['tail']).sum())))
    # Deterministic independent sample, including failures. No selection by lineup outcome.
    rec={};keys=[]
    for cid,g in e[e.contest_id.isin(elig)].groupby("contest_id",sort=False):
        z,_=reconstruct(g)
        if z is None:
            audit.append([y,cid,False,0,0,0,0,None]);continue
        d=z["diag"];audit.append([y,cid,True,d["seconds"],d["snapshot_changes"],d["changes_sub_clock"],d["unexplained_changes"],stmap.get(cid)])
        if d["seconds"]!=2400:continue
        m=g[["espn_game_id","home_espn_team_id","away_espn_team_id"]].dropna().drop_duplicates()
        if len(m)==1:
            r=m.iloc[0]
            keys.append((y,cid,int(r.iloc[0]),int(r.iloc[1]),int(r.iloc[2]),int(am.loc[cid,"home_score"]),int(am.loc[cid,"away_score"])))
        # Persist reconstructed minute summaries and interval snapshots only for clean clock/substitution aligned candidates.
        # Names are within-game labels until crosswalk verification.
        if d["unexplained_changes"]==0:
            for j,side in enumerate(["H","A"]):
                game_features.append([y,cid,str(g.game_date.iloc[0]),str(g.home.iloc[0] if j==0 else g.away.iloc[0]),str(g.away.iloc[0] if j==0 else g.home.iloc[0]),side,json.dumps(dict(z["mins"][j])),int(am.loc[cid,"home_score"] if j==0 else am.loc[cid,"away_score"]),int(am.loc[cid,"away_score"] if j==0 else am.loc[cid,"home_score"])])
        rec[cid]=z
        if len(event_examples)<15:
            for r in g[g.event_type.astype(str).str.contains("sub",case=False)].head(5).itertuples():
                event_examples.append([y,cid,r.period,r.clock,r.event_type,r.event_description,r.player_1,r.player_2])
    sample=sorted(keys,key=lambda x:seed(x[1]))[:60]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:results=list(ex.map(get_espn,sample))
    for item,score,teams,error in results:
        _,cid,gid,ht,at,_,_=item
        if teams is None:ind.append(dict(season=y,contest_id=cid,espn_game_id=gid,error=error));continue
        for j,label in enumerate(["PREVIOUS_TERMINAL","NEXT_INITIAL"]):
            z=compare(rec[cid],teams,j);cc=z.pop("cross")
            ind.append(dict(season=y,contest_id=cid,espn_game_id=gid,model=label,score_match=score,**z,cert_candidate=bool(score and z["minutes_pass"] and z["starter_teams"]==2 and rec[cid]["diag"]["unexplained_changes"]==0)))
            if j==0 and score:
                for side,nc,esp,n in cc:cross.append([y,cid,ht if side==0 else at,nc,esp,n])
        # save exact clock-reconstructed intervals for independently verified sample only
        zz=ind[-2]
        if zz.get("cert_candidate"):
            for p,a0,b,d,l,r,sc in rec[cid]["intervals"]:
                intervals.append([y,cid,p,a0,b,d,json.dumps(l[0]),json.dumps(l[1]),sc[0],sc[1]])
    k=[x for x in audit if x[0]==y];ii=[x for x in ind if x["season"]==y and x.get("model")=="PREVIOUS_TERMINAL"]
    s=dict(season=y,eligible=len(eligible),reconstructed=sum(x[2] for x in k),full_clock=sum(x[3]==2400 for x in k),sub_aligned=sum(x[2] and x[6]==0 for x in k),independent_n=len(ii),independent_minutes_pass=sum(x.get("score_match",False) and x.get("minutes_pass",False) for x in ii),starter_both=sum(x.get("starter_teams")==2 for x in ii),candidate_cert=sum(x.get("cert_candidate",False) for x in ii),mean_player_mae=float(np.mean([x["mae"] for x in ii if x.get("mae") is not None])))
    summ.append(s);jprint("REPAIR",s);del e,rec,st,ss
pd.DataFrame(audit,columns=["season","contest_id","reconstructed","seconds","snapshot_changes","sub_clock_changes","unexplained_changes","provider_seconds"]).to_csv(O/"game_audit.csv",index=False)
pd.DataFrame(ind).to_csv(O/"independent.csv",index=False)
cf=pd.DataFrame(cross,columns=["season","contest_id","espn_team","ncaa_player_id","espn_player_id","name"]).drop_duplicates()
if len(cf):
    c=cf.groupby(["season","espn_team","ncaa_player_id"]).espn_player_id.transform("nunique")
    d=cf.groupby(["season","espn_team","espn_player_id"]).ncaa_player_id.transform("nunique")
    cf["unambiguous"]=(c==1)&(d==1)
cf.to_csv(O/"identity_crosswalk_evidence.csv",index=False)
jprint("CROSSWALK",dict(evidence=len(cf),unique_pairs=len(cf.drop_duplicates(["season","espn_team","ncaa_player_id","espn_player_id"])),unambiguous_evidence=int(cf.unambiguous.sum()) if len(cf) else 0))
pd.DataFrame(intervals,columns=["season","contest_id","period","start","end","seconds","home_names","away_names","home_score_start","away_score_start"]).to_parquet(O/"independent_candidate_intervals.parquet",index=False)
pd.DataFrame(event_examples,columns=["season","contest_id","period","clock","type","description","player1","player2"]).to_csv(O/"sub_examples.csv",index=False)
# Exploratory whole-game rotation forecasting on internal (not independently certified) candidate games.
g=pd.DataFrame(game_features,columns=["season","contest_id","date","team","opp","side","minutes","points","allowed"])
g.to_parquet(O/"internal_candidate_minutes.parquet",index=False)
rows=[]
for y,gy in g.groupby("season"):
    st={}
    for date,day in gy.sort_values("date").groupby("date"):
        for r in day.itertuples():
            u=st.get(r.team,[]);v=st.get(r.opp,[])
            if min(len(u),len(v))<3:continue
            u=u[-5:];v=v[-5:];mn=collections.Counter()
            for p in u[-3:]:mn.update(json.loads(p.minutes))
            top=[n for n,_ in mn.most_common(5)]
            if len(top)!=5:continue
            prior=sum(mn[n] for n in top)/3
            actual=sum(json.loads(r.minutes).get(n,0) for n in top)
            off=np.mean([x.points for x in u]);de=np.mean([x.allowed for x in u]);vo=np.mean([x.points for x in v]);vd=np.mean([x.allowed for x in v])
            m=(off+vd-vo-de)/2
            rows.append(dict(season=int(y),contest_id=r.contest_id,date=date,team=r.team,margin=m,prior=prior,bench_share=1-prior/200,depth=len([n for n,k in mn.items() if k>=30]),off=off,opp_def=vd,delta=actual-prior,drop=int(actual<=prior-10),final_margin=r.points-r.allowed))
        for r in day.itertuples():st.setdefault(r.team,[]).append(r)
rr=pd.DataFrame(rows);rr.to_csv(O/"rotation_cases.csv",index=False);scores=[]
if len(rr):
    train=rr[rr.season==2025]
    for y in [2026,2027]:
        te=rr[rr.season==y]
        if len(train)<50 or len(te)<30 or train['drop'].nunique()<2:continue
        for n,x in [("MARGIN",["margin"]),("ROT_PROFILE",["margin","prior","bench_share","depth","off","opp_def"])]:
            model=make_pipeline(StandardScaler(),Ridge(alpha=25)).fit(train[x],train.delta);p=model.predict(te[x])
            prob=make_pipeline(StandardScaler(),LogisticRegression(C=.1)).fit(train[x],train["drop"]).predict_proba(te[x])[:,1]
            scores.append(dict(season=y,model=n,n=len(te),minutes_mae=float(np.mean(abs(te.delta-p))),brier=float(np.mean((te["drop"]-prob)**2))))
jprint("ROTATION",scores)
(O/"summary.json").write_text(json.dumps(dict(repair=summ,rotation=scores,production_weight=0,limits="Provider event snapshot reconstruction, not independent raw substitution replay. Second half starts not independently certified. Lineup efficiency and SDI2 integration blocked."),indent=2))
