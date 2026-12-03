"""R102 stage 2. Research only; no markets or private data. Uses exact prior artifact."""
import pathlib, json, hashlib, math, re, unicodedata, concurrent.futures
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
P=pathlib.Path("r102_input"); O=pathlib.Path("r102_stage2");O.mkdir(exist_ok=True)
# Artifact root is r102_output or its contents, depending on download behavior.
if not (P/"manifest.json").exists(): P=P/"r102_output"
rng=np.random.default_rng(1022026)
seasons=[2025,2026,2027]; checks=[]; states={}; audits={}; lineups={}; lookup={}
slots=[f"{s}_{i}" for s in ["home","away"] for i in range(1,6)]
def clean(x):
    return "".join(c for c in unicodedata.normalize("NFKD",str(x)).casefold() if c.isalnum())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
manifest=json.loads((P/"manifest.json").read_text())
published={("possessions",2025):"909aa874165e45a07ec6032bd166debaadb820c4c4d2115218a3032659a305fd",("pbp",2025):"7a894ca4a9ae7be4809048e74b248b55de797fce5c93000a34a0c4813af98441",("matchup_stints",2025):"864a2c43ea4e91d15e84841844397b4ce2221dd44c1661f37c1b9e35fbec326b",("possessions",2026):"f9746d7f4e6b30d78b60f2285ab4bc937c269cb244e493aec499b633b5f0cc18",("pbp",2026):"fa503c3ac75cb8ef4a4d27a40d224f6a7cd8d4f8dee4a25bebad7fd2c366f1f7",("matchup_stints",2026):"7cb57c3d73addd98870e46be1cbfb7c062e7af0b49b2aedf6c785921423ebce5",("possessions",2027):"e949fa320916e4b503ef51b865d5a36d19ce69c6bca7022887cde8534bcf53a9",("pbp",2027):"76202c46479ecf2c930b9d607bbc9392676308a196a99f812bc04561285adea6",("matchup_stints",2027):"fe4b29e9cef5f555e4a14402551b1f2f95d96aec9803256487408c7993d69d0e"}
hash_rows=[]
for m in manifest:
    p=P/"raw"/f"ncaa_mbb_{m['dataset']}_{m['season']}.parquet"
    actual=sha(p); expect=published.get((m["dataset"],m["season"]))
    hash_rows.append(dict(season=m["season"],dataset=m["dataset"],computed=actual,artifact_manifest_match=actual==m["sha256"],published_match=actual==expect if expect else None,rows=m["rows"]))
assert all(x["artifact_manifest_match"] for x in hash_rows)
pd.DataFrame(hash_rows).to_csv(O/"hash_audit.csv",index=False)
print("HASH_QA",json.dumps(hash_rows),flush=True)
for y in seasons:
    a=pd.read_csv(P/f"audit_{y}.csv",dtype={"contest_id":str})
    s=pd.read_parquet(P/f"state_{y}.parquet");s.contest_id=s.contest_id.astype(str)
    # Possession-level acceptance: require strictly plausible side counts, terminal clock coverage,
    # and unique contiguous provider possession number per period.
    n=s.groupby(["contest_id","side"]).size().unstack(fill_value=0)
    d=s.groupby("contest_id").duration.sum()
    duplicate=s.duplicated(["contest_id","period","poss_num"],keep=False).groupby(s.contest_id).any()
    alt=(s.side==s.groupby("contest_id").side.shift()).groupby(s.contest_id).sum()
    good=set(n.index[(n.H.between(45,100))&(n.A.between(45,100))])&set(d.index[d.between(2390,2400)])&set(duplicate.index[~duplicate])&set(alt.index[alt<=6])
    s=s[s.contest_id.isin(good)].copy()
    states[y]=s;audits[y]=a
    reg=a[a.regulation.eq(True)&a.stints.notna()].copy()
    criteria={"five_unique":reg.stint5.eq(True),"duration_math":reg.stint_duration_ok.eq(True),"no_clock_gap":reg.stint_gap_max.eq(0),"score_math":reg.stint_score_ok.eq(True),"score_chain":reg.stint_score_chain.eq(True),"total_2400":reg.stint_sec.eq(2400),"home_score":reg.stint_h.eq(reg.home_score),"away_score":reg.stint_a.eq(reg.away_score)}
    q={k:int(v.sum()) for k,v in criteria.items()}
    q["lineup_regulation_n"]=len(reg);q["strict_lineup_all"]=int(reg.lineup_internal_ok.sum())
    q["strict_possessions_games"]=len(good);q["strict_segments"]=len(s)
    q["stint_sec_quantiles"]={str(k):float(v) for k,v in reg.stint_sec.quantile([0,.1,.5,.9,1]).items()}
    q["gap_quantiles"]={str(k):float(v) for k,v in reg.stint_gap_max.quantile([0,.1,.5,.9,1]).items()}
    # Split internal checks, no relaxation treated as certification.
    q["pass_except_gap_total"]=int(pd.DataFrame({k:v for k,v in criteria.items() if k not in ("no_clock_gap","total_2400")}).all(axis=1).sum())
    q["pass_except_score_chain"]=int(pd.DataFrame({k:v for k,v in criteria.items() if k!="score_chain"}).all(axis=1).sum())
    q["season"]=y;checks.append(q)
    print("DIAGNOSTICS",json.dumps(q),flush=True)
    s.to_parquet(O/f"strict_state_{y}.parquet",index=False)
    # Aggregate competitive / noncompetitive and signed margin/time profiles. Explicit descriptive.
    s["state"]=np.where(s.competitive,"COMPETITIVE",np.where(s.noncompetitive,"NONCOMPETITIVE","INTERMEDIATE"))
    pr=s.groupby(["time_band","margin_band"]).agg(n=("pts","size"),mean_pts=("pts","mean"),mean_duration=("duration","mean"),mean_fta=("fta","mean"),mean_ftm=("ftm","mean")).reset_index()
    pr.to_csv(O/f"profile_{y}.csv",index=False)
    print("PROFILE",y,pr[pr.time_band.isin(["FINAL2","H2_LATE"])].to_json(orient="records"),flush=True)
    # Select deterministic source samples for independent ESPN box minutes and scores.
    lpath=P/"raw"/f"ncaa_mbb_matchup_stints_{y}.parquet"
    l=pd.read_parquet(lpath,columns=["contest_id","game_stint_num","start_seconds","end_seconds","duration_seconds"]+slots)
    l.contest_id=l.contest_id.astype(str)
    # source identity mapping: only games with a single known ESPN game ID and consistent teams.
    path=P/"raw"/f"ncaa_mbb_pbp_{y}.parquet"
    m=pd.read_parquet(path,columns=["contest_id","espn_game_id","home_espn_team_id","away_espn_team_id"]).dropna().drop_duplicates()
    m.contest_id=m.contest_id.astype(str);m=m[~m.contest_id.duplicated(False)]
    eligible=reg[reg.stint5.eq(True)&reg.stint_duration_ok.eq(True)].merge(m,on="contest_id")
    eligible["sample_hash"]=eligible.contest_id.map(lambda x:hashlib.sha256(("R102:"+x).encode()).hexdigest())
    sample=eligible.sort_values("sample_hash").head(12)
    for r in sample.itertuples():
        lookup[(y,r.contest_id)]=(int(r.espn_game_id),int(r.home_espn_team_id),int(r.away_espn_team_id),r.home_score,r.away_score)
    lineups[y]=l[l.contest_id.isin(sample.contest_id)].copy()
def independent(item):
    (y,cid),(gid,hi,ai,hscore,ascore)=item
    result=dict(season=y,contest_id=cid,espn_game_id=gid)
    try:
        url="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary"
        r=requests.get(url,params={"event":gid},timeout=(10,25));r.raise_for_status();obj=r.json()
        comp=obj["header"]["competitions"][0]["competitors"]
        scores={int(x["id"]):int(x["score"]) for x in comp}
        result["score_match"]=scores.get(hi)==hscore and scores.get(ai)==ascore
        st=lineups[y][lineups[y].contest_id.eq(cid)]
        errors=[];missing=0;matched=0;oracle_players=0
        for side,tid in [("home",hi),("away",ai)]:
            ours={}
            for row in st.itertuples():
                for i in range(1,6):
                    nm=clean(getattr(row,f"{side}_{i}"))
                    if nm:ours[nm]=ours.get(nm,0)+row.duration_seconds/60
            teams=[t for t in obj["boxscore"]["players"] if int(t["team"]["id"])==tid]
            if len(teams)!=1:raise ValueError("ESPN team missing")
            oracle={}
            for section in teams[0]["statistics"]:
                labels=section.get("labels",[])
                if "MIN" not in labels:continue
                k=labels.index("MIN")
                for p in section.get("athletes",[]):
                    stats=p.get("stats",[])
                    if len(stats)<=k or stats[k] in ("--","",None):continue
                    v=stats[k]
                    if ":" in str(v):
                        mn,sec=str(v).split(":");v=float(mn)+float(sec)/60
                    else:v=float(v)
                    if v<=0:continue
                    nm=clean(p["athlete"]["displayName"])
                    if nm in oracle:raise ValueError("ambiguous normalized name")
                    oracle[nm]=v
            oracle_players+=len(oracle)
            missing+=len(set(ours)-set(oracle))+len(set(oracle)-set(ours))
            for nm in set(ours)&set(oracle):
                errors.append(abs(ours[nm]-oracle[nm]));matched+=1
        result.update(oracle_players=oracle_players,matched=matched,unmatched=missing,max_min_error=max(errors) if errors else None,mean_min_error=float(np.mean(errors)) if errors else None,minutes_pass=bool(result["score_match"] and missing==0 and matched>0 and max(errors)<=1.01))
    except Exception as e:result["error"]=str(e)
    return result
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex: ind=list(ex.map(independent,lookup.items()))
pd.DataFrame(ind).to_csv(O/"independent_lineup_pilot.csv",index=False)
print("INDEPENDENT",json.dumps(ind),flush=True)
# Dynamic simulation is an experimental pregame proxy; no lineup features and no live state inputs.
# Only stricter quality games. Prior season state laws, current-season team histories from earlier dates.
def prior_laws(train):
    # Joint discrete outcome/duration support, duration rounded and clipped for simulation.
    x=train.copy();x["point"]=x.pts.astype(int).clip(0,6);x["sec"]=x.duration.round().astype(int).clip(1,90)
    times=["H1","H2_EARLY","H2_LATE","FINAL2"]
    bands=["TRAIL25","TRAIL10","TRAIL6","CLOSE5","LEAD6","LEAD10","LEAD25"]
    laws={}
    for ti,t in enumerate(times):
        z=x[x.time_band.eq(t)]
        if not len(z):z=x
        b=z.groupby(["point","sec"]).size().reindex(pd.MultiIndex.from_product([range(7),range(1,91)]),fill_value=0).to_numpy(float)
        b/=b.sum()
        for bi,band in enumerate(bands):
            zz=z[z.margin_band.eq(band)]
            c=zz.groupby(["point","sec"]).size().reindex(pd.MultiIndex.from_product([range(7),range(1,91)]),fill_value=0).to_numpy(float)
            laws[(ti,bi)]=(c+200*b)/(c.sum()+200)
        laws[(ti,7)]=b
    pts=np.repeat(np.arange(7),90);secs=np.tile(np.arange(1,91),7)
    # Each quantized strength shift applies relative to time-only law via exponential tilt.
    bank={}
    for (ti,bi),p in laws.items():
        base=laws[(ti,7)]
        for k in range(-12,13):
            target=np.clip(np.dot(base,pts)+k*.05,.35,2.1)
            lo,hi=-5.,5.
            for _ in range(20):
                l=(lo+hi)/2;w=base*np.exp(l*pts);mean=np.dot(w,pts)/w.sum()
                if mean<target:lo=l
                else:hi=l
            w=p*np.exp((lo+hi)/2*pts);w/=w.sum()
            bank[(ti,bi,k)]=np.cumsum(w)
    return bank,pts,secs
def simulate(bank,pts,secs,home_ppp,away_ppp,pace,dynamic,seed,draws=160):
    rr=np.random.default_rng(seed)
    H=np.zeros(draws,int);A=H.copy();clock=np.full(draws,2400.);off=rr.integers(0,2,draws)
    scale=np.clip(69/pace,.8,1.25)
    # baseline strength centered on 1.05; fixed strength and seed shared across variants
    ks=np.clip(np.round((np.array([home_ppp,away_ppp])-1.05)/.05),-12,12).astype(int)
    for _ in range(260):
        idx=np.flatnonzero(clock>0)
        if not len(idx):break
        ti=np.select([clock[idx]>1200,clock[idx]>600,clock[idx]>120],[0,1,2],default=3)
        m=np.where(off[idx]==0,H[idx]-A[idx],A[idx]-H[idx])
        bi=np.select([m<=-25,m<=-10,m< -5,m<=5,m<10,m<25],[0,1,2,3,4,5],default=6) if dynamic else np.full(len(idx),7)
        combos=np.stack([ti,bi,ks[off[idx]]],axis=1);u=rr.random(len(idx))
        for a,b,k in np.unique(combos,axis=0):
            wh=np.flatnonzero((ti==a)&(bi==b)&(ks[off[idx]]==k));j=idx[wh]
            ix=np.minimum(np.searchsorted(bank[(int(a),int(b),int(k))],u[wh]),len(pts)-1)
            dur=np.maximum(1,secs[ix]*scale);p=pts[ix]
            # Exclude scores that would occur after half/game expires; no overtime.
            boundary=np.where(clock[j]>1200,1200,0);remaining=clock[j]-boundary
            scored=dur<=remaining
            H[j]+=p*scored*(off[j]==0);A[j]+=p*scored*(off[j]==1)
            clock[j]=np.maximum(boundary,clock[j]-dur)
            off[j]=1-off[j]
    return H,A
def game_features(s):
    # Stable team labels from source, no cross-season name joins. Only earlier matched dates.
    g=s.groupby(["contest_id","game_date","home","away","side"]).agg(points=("pts","sum"),poss=("pts","size")).reset_index()
    h=g[g.side.eq("H")].drop(columns="side").rename(columns={"points":"hp","poss":"hn"})
    a=g[g.side.eq("A")].drop(columns="side").rename(columns={"points":"ap","poss":"an"})
    gg=h.merge(a,on=["contest_id","game_date","home","away"],validate="one_to_one").sort_values("game_date")
    st={};rows=[]
    for date,day in gg.groupby("game_date",sort=True):
        for r in day.itertuples():
            u=st.get(r.home,[0,0,0,0,0]);v=st.get(r.away,[0,0,0,0,0])
            if min(u[0],v[0])<3:continue
            def off(x):return (x[1]+350*1.05)/(x[2]+350)
            def defense(x):return (x[3]+350*1.05)/(x[4]+350)
            ph=np.clip(off(u)+defense(v)-1.05,.55,1.65)
            pa=np.clip(off(v)+defense(u)-1.05,.55,1.65)
            pace=((u[2]+5*69)/(u[0]+5)+(v[2]+5*69)/(v[0]+5))/2
            rows.append(dict(contest_id=r.contest_id,date=str(date),home=r.home,away=r.away,hp=r.hp,ap=r.ap,ph=ph,pa=pa,pace=pace))
        for r in day.itertuples():
            for team,pts,n,opppts,oppn in [(r.home,r.hp,r.hn,r.ap,r.an),(r.away,r.ap,r.an,r.hp,r.hn)]:
                z=st.setdefault(team,[0,0,0,0,0]);z[0]+=1;z[1]+=pts;z[2]+=n;z[3]+=opppts;z[4]+=oppn
    return rows
simrows=[]
for y in [2026,2027]:
    if not len(states[y-1]) or not len(states[y]):continue
    bank,pts,secs=prior_laws(states[y-1])
    rows=game_features(states[y])
    # Fixed hash sample, not selected on outcomes; compare identical sampled games.
    rows=sorted(rows,key=lambda r:hashlib.sha256(("R102-dynamic:"+r["contest_id"]).encode()).hexdigest())[:(240 if y==2026 else 120)]
    for r in rows:
        seed=int(hashlib.sha256(r["contest_id"].encode()).hexdigest()[:8],16)
        for dynamic in [False,True]:
            H,A=simulate(bank,pts,secs,r["ph"],r["pa"],r["pace"],dynamic,seed)
            m=H-A;t=H+A
            p=float(np.mean((m>0)+.5*(m==0)));p25=float(np.mean(np.abs(m)>=25))
            simrows.append(dict(season=y,model="DYNAMIC" if dynamic else "TIME_ONLY",**r,mean_margin=float(np.mean(m)),mean_total=float(np.mean(t)),p_home=p,p25=p25,margin_q10=float(np.quantile(m,.1)),margin_q90=float(np.quantile(m,.9)),total_q10=float(np.quantile(t,.1)),total_q90=float(np.quantile(t,.9))))
    print("SIM_FINISHED",y,len(rows),flush=True)
sim=pd.DataFrame(simrows);sim.to_csv(O/"dynamic_cases.csv",index=False)
summary=[]
if len(sim):
    for (y,m),g in sim.groupby(["season","model"]):
        am=g.hp-g.ap;at=g.hp+g.ap
        summary.append(dict(season=int(y),model=m,n=len(g),margin_mae=float(np.mean(abs(am-g.mean_margin))),total_mae=float(np.mean(abs(at-g.mean_total))),winner_accuracy=float(np.mean((g.p_home>=.5)==(am>0))),win_brier=float(np.mean((g.p_home-(am>0))**2)),blowout_brier=float(np.mean((g.p25-(abs(am)>=25))**2)),blowout_actual=float(np.mean(abs(am)>=25)),blowout_pred=float(np.mean(g.p25)),margin_80=float(np.mean((am>=g.margin_q10)&(am<=g.margin_q90))),total_80=float(np.mean((at>=g.total_q10)&(at<=g.total_q90)))))
print("DYNAMIC_SCORECARD",json.dumps(summary),flush=True)
(O/"summary.json").write_text(json.dumps(dict(diagnostics=checks,independent=ind,simulation=summary,production_weight=0),indent=2,default=str))
