"""R102 market-blind public NCAA acquisition and validation. Research only."""
import hashlib, json, os, pathlib, datetime, gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
ROOT=pathlib.Path("r102_output"); ROOT.mkdir(exist_ok=True)
RAW=ROOT/"raw"; RAW.mkdir(exist_ok=True)
BASE="https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SEASONS=[2025,2026,2027]
TAGS=["possessions","pbp","matchup_stints","lineups","schedule"]
manifest=[]
def acquire(season,kind):
    tag="ncaa_mbb_"+kind
    name=f"{tag}_{season}.parquet"; url=f"{BASE}/{tag}/{name}"
    path=RAW/name
    response=requests.get(url,stream=True,timeout=(20,180)); response.raise_for_status()
    h=hashlib.sha256()
    with path.open("wb") as f:
        for chunk in response.iter_content(1024*1024):
            f.write(chunk);h.update(chunk)
    pf=pq.ParquetFile(path)
    manifest.append(dict(season=season,dataset=kind,url=url,bytes=path.stat().st_size,sha256=h.hexdigest(),rows=pf.metadata.num_rows,columns=pf.schema_arrow.names,retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print("ACQUIRED",season,kind,path.stat().st_size,pf.metadata.num_rows,flush=True)
    return path
def load(path,required,optional=()):
    names=pq.ParquetFile(path).schema_arrow.names
    absent=set(required)-set(names)
    if absent: raise ValueError(f"{path.name} missing {absent}")
    return pd.read_parquet(path,columns=list(required)+[c for c in optional if c in names and c not in required])
def quant_state(m,remain):
    # Signed margin from offense perspective. Explicit pre-possession cutoffs.
    if remain>1200: time="H1"
    elif remain>600: time="H2_EARLY"
    elif remain>120: time="H2_LATE"
    else: time="FINAL2"
    band="TRAIL25" if m<=-25 else "TRAIL10" if m<=-10 else "TRAIL6" if m<-5 else "CLOSE5" if m<=5 else "LEAD6" if m<10 else "LEAD10" if m<25 else "LEAD25"
    return time,band
def analyze(season,paths):
    sch=load(paths["schedule"],["contest_id","game_date","home_score","away_score","home","away"])
    sch=sch.dropna(subset=["home_score","away_score"]).copy()
    sch["contest_id"]=sch.contest_id.astype(str)
    sch=sch.drop_duplicates()
    sch=sch[~sch.contest_id.duplicated(False)].set_index("contest_id")
    pcols=["contest_id","period","poss_num","poss_team","home_score","away_score","pts","home","away"]
    slots=[f"{s}_{i}" for s in ["home","away"] for i in range(1,6)]
    p=load(paths["possessions"],pcols,["espn_game_id","poss_team_espn_team_id","home_espn_team_id","away_espn_team_id","last_event_time","first_shot_type","last_event_type"]+[f"{s}_{i}_player_id" for s in ["home","away"] for i in range(1,6)])
    p["contest_id"]=p.contest_id.astype(str)
    # Possession source may split rows by lineup; sum points by team within contest.
    p["hpts"]=np.where(p.poss_team==p.home,p.pts,0);p["apts"]=np.where(p.poss_team==p.away,p.pts,0)
    p["unmapped"]=(p.poss_team!=p.home)&(p.poss_team!=p.away)&(p.pts!=0)
    ps=p.groupby("contest_id").agg(poss_h=("hpts","sum"),poss_a=("apts","sum"),unmapped=("unmapped","sum"),pos_rows=("pts","size"))
    del p;gc.collect()
    fields=["contest_id","period","game_seconds","clock","home_score","away_score","poss_num","poss_team","home","away","event_type","event_result","event_team","shot_value"]
    e=load(paths["pbp"],fields,["event_length","poss_length","sub_deviate","espn_game_id","home_espn_team_id","away_espn_team_id"]+slots)
    e["contest_id"]=e.contest_id.astype(str)
    e["_order"]=np.arange(len(e))
    # Trust provider row order, never sort same-clock events by lexical event description.
    e=e.sort_values(["contest_id","_order"],kind="stable")
    grp=e.groupby("contest_id",sort=False)
    e["ph"]=grp.home_score.shift().fillna(0)
    e["pa"]=grp.away_score.shift().fillna(0)
    e["dh"]=e.home_score-e.ph;e["da"]=e.away_score-e.pa
    e["bad_score"]=(e.dh<0)|(e.da<0)|(e.dh>4)|(e.da>4)|((e.dh>0)&(e.da>0))
    e["bad_clock"]=(grp.period.diff()<0)|((grp.period.diff()==0)&(grp.game_seconds.diff()<0))
    # game_seconds semantics tested below: elapsed expected. Clock text is independent.
    clock=e.clock.astype(str).str.extract(r"^(\d+):(\d+(?:\.\d+)?)$")
    e["clock_s"]=pd.to_numeric(clock[0],errors="coerce")*60+pd.to_numeric(clock[1],errors="coerce")
    e["clock_bad"]=(grp.period.diff()==0)&(e.groupby("contest_id").clock_s.diff()>0)
    e["ft_event"]=e.event_type.astype(str).str.contains("free.?throw",case=False,regex=True)
    e["ft_pts"]=np.where(e.ft_event,e.dh+e.da,0)
    e["sub_event"]=e.event_type.astype(str).str.contains("substitut",case=False)
    ga=e.groupby("contest_id").agg(pbp_h=("home_score","last"),pbp_a=("away_score","last"),bad_score=("bad_score","sum"),bad_clock=("clock_bad","sum"),max_period=("period","max"),events=("period","size"),sub_events=("sub_event","sum"),clock_known=("clock_s","count"))
    audit=sch[["game_date","home_score","away_score","home","away"]].join(ps).join(ga)
    audit["pbp_match"]=(audit.pbp_h==audit.home_score)&(audit.pbp_a==audit.away_score)&(audit.bad_score==0)&(audit.bad_clock==0)
    audit["poss_match"]=(audit.poss_h==audit.home_score)&(audit.poss_a==audit.away_score)&(audit.unmapped==0)
    audit["regulation"]=audit.max_period==2
    # Contiguous provider possession groups. No merging repeated disconnected possession IDs.
    e["new"]=(e.contest_id!=e.contest_id.shift())|(e.period!=e.period.shift())|(e.poss_num!=e.poss_num.shift())|(e.poss_team!=e.poss_team.shift())
    e["segment"]=e["new"].cumsum()
    s=e.groupby("segment",sort=False).agg(contest_id=("contest_id","first"),period=("period","first"),poss_num=("poss_num","first"),off=("poss_team","first"),home=("home","first"),away=("away","first"),start_h=("ph","first"),start_a=("pa","first"),end_h=("home_score","last"),end_a=("away_score","last"),clock_first=("clock_s","first"),clock_last=("clock_s","last"),dh=("dh","sum"),da=("da","sum"),fta=("ft_event","sum"),ftm=("ft_pts","sum"),sub_events=("sub_event","sum"))
    s["prev_clock"]=s.groupby(["contest_id","period"]).clock_last.shift().fillna(1200)
    s["duration"]=s.prev_clock-s.clock_last
    s["remain"]=np.where(s.period==1,1200+s.prev_clock,s.prev_clock)
    s["side"]=np.where(s.off==s.home,"H",np.where(s.off==s.away,"A","?"))
    s["margin"]=np.where(s.side=="H",s.start_h-s.start_a,s.start_a-s.start_h)
    s["pts"]=np.where(s.side=="H",s.dh,s.da)
    s["other_pts"]=np.where(s.side=="H",s.da,s.dh)
    s["usable"]=(s.side!="?")&s.poss_num.notna()&s.duration.between(0,120)&(s.other_pts==0)&s.pts.between(0,6)&s.period.isin([1,2])
    good=set(audit.index[audit.pbp_match&audit.poss_match&audit.regulation])
    # Game-level segment quality: all positive points must be represented; no dropped scoring segments.
    ss=s[s.usable].groupby("contest_id").apply(lambda x:pd.Series({"seg_h":x.loc[x.side=="H","pts"].sum(),"seg_a":x.loc[x.side=="A","pts"].sum(),"segments":len(x)}),include_groups=False)
    audit=audit.join(ss)
    audit["segment_match"]=(audit.seg_h==audit.home_score)&(audit.seg_a==audit.away_score)
    good=good & set(audit.index[audit.segment_match])
    s=s[s.usable&s.contest_id.isin(good)].copy()
    s[["time_band","margin_band"]]=pd.DataFrame([quant_state(m,r) for m,r in zip(s.margin,s.remain)],index=s.index)
    s["season"]=season;s["game_date"]=s.contest_id.map(audit.game_date)
    s["noncompetitive"]=(s.remain<=600)&(s.margin.abs()>=25)
    s["competitive"]=s.margin.abs()<=5
    # Stint QA against official schedule and continuity; names not independent identities.
    l=load(paths["matchup_stints"],["contest_id","game_stint_num","period","start_seconds","end_seconds","duration_seconds","start_home_score","start_away_score","end_home_score","end_away_score","home_pts","away_pts"]+slots)
    l["contest_id"]=l.contest_id.astype(str);l=l.sort_values(["contest_id","game_stint_num"],kind="stable")
    l["valid5"]=l[slots[:5]].notna().all(axis=1)&l[slots[5:]].notna().all(axis=1)&(l[slots[:5]].nunique(axis=1)==5)&(l[slots[5:]].nunique(axis=1)==5)
    l["dur_ok"]=(l.end_seconds-l.start_seconds==l.duration_seconds)&(l.duration_seconds>=0)
    l["gap"]=l.start_seconds-l.groupby("contest_id").end_seconds.shift().fillna(0)
    l["score_ok"]=(l.end_home_score-l.start_home_score==l.home_pts)&(l.end_away_score-l.start_away_score==l.away_pts)
    l["score_chain"]=(l.start_home_score==l.groupby("contest_id").end_home_score.shift().fillna(0))&(l.start_away_score==l.groupby("contest_id").end_away_score.shift().fillna(0))
    la=l.groupby("contest_id").agg(stint5=("valid5","all"),stint_duration_ok=("dur_ok","all"),stint_gap_max=("gap",lambda x:x.abs().max()),stint_score_ok=("score_ok","all"),stint_score_chain=("score_chain","all"),stint_sec=("duration_seconds","sum"),stint_h=("home_pts","sum"),stint_a=("away_pts","sum"),stints=("game_stint_num","size"))
    audit=audit.join(la)
    audit["lineup_internal_ok"]=audit.stint5.eq(True)&audit.stint_duration_ok.eq(True)&audit.stint_gap_max.eq(0)&audit.stint_score_ok.eq(True)&audit.stint_score_chain.eq(True)&audit.stint_sec.eq(2400)&audit.stint_h.eq(audit.home_score)&audit.stint_a.eq(audit.away_score)&audit.regulation
    audit["season"]=season
    audit.to_csv(ROOT/f"audit_{season}.csv")
    s.to_parquet(ROOT/f"state_{season}.parquet",index=False)
    # Structural profiles are descriptive, not causal and not independently D1-certified.
    profile=s.groupby(["time_band","margin_band"]).agg(n=("pts","size"),points=("pts","sum"),seconds=("duration","sum"),fta=("fta","sum"),ftm=("ftm","sum"),sub_events=("sub_events","sum")).reset_index()
    profile.to_csv(ROOT/f"profile_{season}.csv",index=False)
    stats=dict(season=season,schedule_games=len(audit),pbp_games=len(ga),possession_games=len(ps),pbp_pass=int(audit.pbp_match.sum()),possession_pass=int(audit.poss_match.sum()),strict_regulation_games=len(good),segments=len(s),lineup_games=len(la),lineup_internal_pass=int(audit.lineup_internal_ok.sum()),profile=profile.to_dict("records"))
    print("AUDIT",json.dumps({k:v for k,v in stats.items() if k!="profile"}),flush=True)
    return stats
def test():
    assert quant_state(0,2000)==("H1","CLOSE5")
    assert quant_state(25,100)==("FINAL2","LEAD25")
    assert quant_state(-25,100)==("FINAL2","TRAIL25")
    assert quant_state(-6,601)==("H2_EARLY","TRAIL6")
def run():
    test(); reports=[];errors=[]
    for season in SEASONS:
        paths={}
        for kind in TAGS:
            try: paths[kind]=acquire(season,kind)
            except Exception as e: errors.append({"season":season,"dataset":kind,"error":str(e)});print("DOWNLOAD_ERROR",season,kind,str(e),flush=True)
        (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
        try:
            if all(k in paths for k in ["schedule","possessions","pbp","matchup_stints"]): reports.append(analyze(season,paths))
        except Exception as e:
            import traceback;traceback.print_exc()
            errors.append({"season":season,"analysis_error":str(e)})
        gc.collect()
    # Out-of-season conditional forecasting, strictly held 2026 season.
    results=[]
    if all((ROOT/f"state_{y}.parquet").exists() for y in [2025,2026]):
        a=pd.read_parquet(ROOT/"state_2025.parquet"); b=pd.read_parquet(ROOT/"state_2026.parquet")
        if len(a) and len(b):
            for target in ["pts","duration","fta"]:
                base=a.groupby("time_band")[target].mean()
                g=a.groupby(["time_band","margin_band"])[target].agg(["sum","count"])
                g["mean"]=(g["sum"]+200*g.index.get_level_values(0).map(base))/(g["count"]+200)
                pred0=b.time_band.map(base); pred1=b.set_index(["time_band","margin_band"]).index.map(g["mean"])
                pred1=np.where(pd.isna(pred1),pred0,pred1)
                results.append(dict(target=target,n=len(b),base_mae=float(np.mean(np.abs(b[target]-pred0))),state_mae=float(np.mean(np.abs(b[target]-pred1))),base_rmse=float(np.sqrt(np.mean((b[target]-pred0)**2))),state_rmse=float(np.sqrt(np.mean((b[target]-pred1)**2)))))
    out=dict(reports=reports,errors=errors,state_holdout=results,production_weight=0,limits="Provider schedule is same-source; lineup internal continuity is not independent minute certification. No exact champion or pregame dynamic simulation.")
    (ROOT/"summary.json").write_text(json.dumps(out,indent=2,default=str))
    print("R102_SUMMARY",json.dumps({**out,"reports":[{k:v for k,v in x.items() if k!="profile"} for x in reports]},default=str),flush=True)
    if not reports: raise SystemExit(1)
if __name__=="__main__":run()
