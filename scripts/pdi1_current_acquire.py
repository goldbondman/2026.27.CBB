import hashlib,json,collections,datetime
from pathlib import Path
import requests,pandas as pd,numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss,log_loss,mean_absolute_error

OUT=Path("pdi1_current_results"); OUT.mkdir(exist_ok=True)
RAW=Path("pdi1_current_archive"); RAW.mkdir(exist_ok=True)
manifest=[]; failures=[]; summaries=[]; game_rows=[]; mechanisms=[]; runs=[]; sequences=[]; diagnostic=[]
def fetch(kind,year):
    name=f"ncaa_mbb_{kind}_{year}.parquet"
    urls=[f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_{kind}/{name}",f"https://raw.githubusercontent.com/sportsdataverse/ncaa-mbb-hoops-data/main/mbb/{kind}/parquet/{name}"]
    for url in urls:
        try:
            path=RAW/name
            with requests.get(url,stream=True,timeout=(15,120)) as r:
                r.raise_for_status()
                with path.open("wb") as f:
                    for chunk in r.iter_content(1024*1024): f.write(chunk)
            import pyarrow.parquet as pq
            pf=pq.ParquetFile(path)
            sha=hashlib.file_digest(path.open("rb"),"sha256").hexdigest()
            manifest.append(dict(season=year,kind=kind,url=url,bytes=path.stat().st_size,sha256=sha,rows=pf.metadata.num_rows,columns=pf.schema_arrow.names))
            return path
        except Exception as e: failures.append(dict(season=year,kind=kind,url=url,error=str(e)[:400]))
    return None
def cols(path,required):
    import pyarrow.parquet as pq
    have=pq.ParquetFile(path).schema_arrow.names
    missing=set(required)-set(have)
    if missing: raise ValueError("Missing required fields: "+str(missing))
    return pd.read_parquet(path,columns=required)
def rate(x): return float(np.mean(x)) if len(x) else None
for year in (2027,):
    paths={k:fetch(k,year) for k in ("possessions","pbp","schedule")}
    if not all(paths.values()): continue
    try:
        a=cols(paths["possessions"],["contest_id","espn_game_id","game_date","period","poss_num","poss_team_espn_team_id","home_espn_team_id","away_espn_team_id","home_score","away_score","pts","home","away","poss_team","home_ncaa_team_id","away_ncaa_team_id","poss_team_ncaa_team_id","start_event_type","last_event_type","first_shot_type","is_transition","is_garbage_time"])
        b=cols(paths["pbp"],["contest_id","poss_num","period","poss_team_espn_team_id","home_score","away_score","event_type","event_result","shot_value","event_team_espn_team_id","poss_team_ncaa_team_id","home_ncaa_team_id","away_ncaa_team_id"])
        sc=cols(paths["schedule"],["contest_id","home_score","away_score"]).drop_duplicates()
        sc=sc[~sc.contest_id.duplicated(False)].set_index("contest_id")
        # Reconstruct score changes in source row order; never use betting or WP data.
        # Normalize provider string IDs to nullable integers, never coerce ambiguous IDs to a valid team.
        for c in ("poss_team_espn_team_id","home_espn_team_id","away_espn_team_id","espn_game_id"):
            a[c]=pd.to_numeric(a[c],errors="coerce").astype("Int64")
        for c in ("poss_team_espn_team_id","event_team_espn_team_id"):
            b[c]=pd.to_numeric(b[c],errors="coerce").astype("Int64")
        b=b.assign(dh=b.groupby("contest_id",sort=False).home_score.diff().fillna(b.home_score),da=b.groupby("contest_id",sort=False).away_score.diff().fillna(b.away_score))
        # Assign score increments to offense only when the score-changing side agrees with the source possession.
        # Possession reconciliation uses source possession ID, not an independently certified detector.
        b["eventpts"]=b.dh+b.da
        bg=b[b.poss_num.notna() & b.poss_team_espn_team_id.notna()].groupby(["contest_id","period","poss_num","poss_team_espn_team_id"],sort=False).eventpts.sum()
        pbpf=b.groupby("contest_id",sort=False).agg(h=("home_score","last"),a=("away_score","last"),minh=("dh","min"),mina=("da","min"),period=("period","max"))
        reasons=collections.Counter(); n=0; possession_n=0; rec_n=0; rec_equal=0
        for gid,g in a.groupby("contest_id",sort=False):
            if str(g.game_date.iloc[0])[:10]>"2026-12-02": reasons["after_cutoff"]+=1;continue
            if gid not in sc.index or gid not in pbpf.index: reasons["missing_schedule_or_pbp"]+=1; continue
            if g[["poss_num","poss_team_espn_team_id","home_espn_team_id","away_espn_team_id","pts","period"]].isna().any().any(): reasons["missing_ids_or_points"]+=1;continue
            if g.duplicated(["period","poss_num"]).any(): reasons["duplicate_possession_key"]+=1;continue
            if set(g.period)!={1,2} or pbpf.loc[gid,"period"]!=2: reasons["non_regulation_or_period_gap"]+=1;continue
            if pbpf.loc[gid,"minh"]<0 or pbpf.loc[gid,"mina"]<0: reasons["score_revision"]+=1;continue
            home=int(g.home_espn_team_id.iloc[0]);away=int(g.away_espn_team_id.iloc[0])
            flags=[]
            if home==away: flags.append("same_home_away")
            if g.home_espn_team_id.nunique()!=1 or g.away_espn_team_id.nunique()!=1: flags.append("varying_game_ids")
            if set(g.poss_team_espn_team_id)!={home,away}: flags.append("possession_id_set")
            if (g.pts<0).any(): flags.append("negative_points")
            if flags:
                for flag in flags:reasons["detail_"+flag]+=1
                if sum(x["year"]==year for x in diagnostic)<8:
                    diagnostic.append(dict(year=year,contest=str(gid),flags=flags,home=home,away=away,poss_ids=list(map(str,g.poss_team_espn_team_id.unique())),poss_names=list(map(str,g.poss_team.unique())),home_names=list(map(str,g.home.unique())),away_names=list(map(str,g.away.unique())),home_ncaa=list(map(str,g.home_ncaa_team_id.unique())),away_ncaa=list(map(str,g.away_ncaa_team_id.unique())),poss_ncaa=list(map(str,g.poss_team_ncaa_team_id.unique())),min_pts=float(g.pts.min()),max_pts=float(g.pts.max())))
                # Do not reassign ambiguous identities; only reject the affected game.
                reasons["identity_or_points"]+=1;continue
            h=int(g.loc[g.poss_team_espn_team_id==home,"pts"].sum());v=int(g.loc[g.poss_team_espn_team_id==away,"pts"].sum())
            if (h,v)!=(sc.loc[gid,"home_score"],sc.loc[gid,"away_score"]) or (h,v)!=(pbpf.loc[gid,"h"],pbpf.loc[gid,"a"]): reasons["score_mismatch"]+=1;continue
            keys=pd.MultiIndex.from_arrays([g.contest_id,g.period,g.poss_num,g.poss_team_espn_team_id])
            recon=bg.reindex(keys).to_numpy()
            rec_n+=len(g);rec_equal+=int(np.sum(recon==g.pts.to_numpy()))
            if np.any(~np.isfinite(recon)) or np.any(recon!=g.pts.to_numpy()):reasons["pbp_possession_points_mismatch"]+=1;continue
            g=g.sort_values(["period","poss_num"],kind="stable")
            n+=1;possession_n+=len(g)
            # Source start/termination categories; unknown stays unknown.
            for t,u in ((home,away),(away,home)):
                x=g[g.poss_team_espn_team_id==t]
                if len(x)<35:continue
                empty=x.pts.eq(0); ends=x.last_event_type.fillna("UNKNOWN").astype(str)
                starts=x.start_event_type.fillna("UNKNOWN").astype(str)
                starts=starts.mask(x.period.ne(x.period.shift()),"PERIOD_START")
                for label,ct in ends.value_counts().items():mechanisms.append((year,"END",label,int(ct)))
                for label,ct in starts.value_counts().items():mechanisms.append((year,"START",label,int(ct)))
                maxrun=0;allrun=[];trials=[];prev_empty=[];prev_turn=[];cur_run=0
                for period,z in x.groupby("period",sort=True):
                    zz=z.pts.to_numpy();tt=z.last_event_type.fillna("UNKNOWN").astype(str).str.contains("turnover",case=False).to_numpy()
                    run=0
                    for i,val in enumerate(zz):
                        if val==0:run+=1
                        else:
                            if run:allrun.append((run,False))
                            run=0
                        maxrun=max(maxrun,run)
                        if i>0:
                            trials.append(int(val>0))
                            prev_empty.append(bool(zz[i-1]==0))
                            prev_turn.append(bool(tt[i-1]))
                            sequences.append((year,int(zz[i-1]==0),int(tt[i-1]),int(val>0)))
                    if run:allrun.append((run,True))
                for length,censored in allrun:runs.append((year,length,censored))
                arr=np.array(trials);pe=np.array(prev_empty,dtype=bool);pt=np.array(prev_turn,dtype=bool)
                h1=x[x.period==1];h2=x[x.period==2]
                game_rows.append(dict(year=year,contest=str(gid),espn_game_id=None if g.espn_game_id.isna().all() else int(g.espn_game_id.dropna().iloc[0]),date=str(x.game_date.iloc[0]),team=t,opp=u,home=int(t==home),points=int(x.pts.sum()),poss=len(x),empty=float(empty.mean()),tov=float(ends.str.contains("turnover",case=False).mean()),maxrun=maxrun,recover_empty=rate(arr[pe]),recover_tov=rate(arr[pt]),recover_other=rate(arr[~pt]),tov_trials=int(pt.sum()),tov_recover=int(arr[pt].sum()),h1_ppp=float(h1.pts.mean()),h2_ppp=float(h2.pts.mean()),trans=float(x.is_transition.mean()),no_shot=float(x.first_shot_type.isna().mean()),h1_pts=int(h1.pts.sum()),h2_pts=int(h2.pts.sum())))
        summaries.append(dict(year=year,raw_possession_rows=len(a),raw_pbp_rows=len(b),source_games=a.contest_id.nunique(),validated_games=n,validated_possessions=possession_n,pbp_compare_rows=rec_n,pbp_compare_equal=rec_equal,excluded=dict(reasons)))
    except Exception as e:failures.append(dict(season=year,error=repr(e)))
# Actual game-specific histories: reset each season, date blocks.
df=pd.DataFrame(game_rows)
metrics=[];case=[]
if len(df):
    df.to_csv(OUT/"team_game.csv",index=False)
    for j in range(0,len(df),250): (OUT/f"team_{j//250:03d}.json").write_text(df.iloc[j:j+250].to_json(orient="records"))
    for year in sorted(df.year.unique()):
        z=df[df.year==year]
        for prev in ("empty","tov"):
            ss=[r for r in sequences if r[0]==year and r[1 if prev=="empty" else 2]]
            metrics.append(dict(year=int(year),target="recover_after_"+prev,n=len(ss),rate=rate([r[3] for r in ss])))
        for length in (3,5,8):
            a=[r for r in runs if r[0]==year]
            # Censoring explicitly reported; completed runs only for completed-run distribution.
            metrics.append(dict(year=int(year),target="completed_run_ge_"+str(length),n=sum(not r[2] for r in a),rate=rate([r[1]>=length for r in a if not r[2]]),censored=sum(r[2] for r in a)))
        H=collections.defaultdict(list);D=collections.defaultdict(list)
        for day,g in z.sort_values("date").groupby("date",sort=True):
            for r in g.to_dict("records"):
                a,b=H[r["team"]],D[r["opp"]]
                if min(len(a),len(b))<3:continue
                def m(rows,k):return float(np.mean([v[k] for v in rows]))
                base=[m(a,"points"),m(b,"points"),m(a,"poss"),m(b,"poss"),r["home"]]
                seq=[m(a,"empty"),m(b,"empty"),m(a,"tov"),m(b,"tov"),m(a,"maxrun"),m(b,"maxrun"),m(a,"h2_ppp")-m(a,"h1_ppp"),m(b,"h2_ppp")-m(b,"h1_ppp"),m(a,"no_shot"),m(b,"no_shot"),m(a,"trans"),m(b,"trans")]
                case.append(dict(year=int(year),date=day,team=r["team"],opp=r["opp"],contest=r["contest"],base=base,seq=seq,points=r["points"],drought=int(r["maxrun"]>=5),deterioration=int(r["h2_ppp"]<=r["h1_ppp"]-.15),tov_trials=r["tov_trials"],tov_recover=r["tov_recover"]))
            for r in g.to_dict("records"):H[r["team"]].append(r);D[r["opp"]].append(r)
    train=[r for r in case if r["year"]==2025];test=[r for r in case if r["year"]==2026]
    for target in ("points","drought","deterioration","tov_recovery"):
        tr=train;te=test
        if target=="tov_recovery":
            # Binomial expansion of actual next-possession outcome; pregame inputs repeated, not in-game labels.
            tr=[dict(r,y=int(i<r["tov_recover"])) for r in train for i in range(r["tov_trials"])]
            te=[dict(r,y=int(i<r["tov_recover"])) for r in test for i in range(r["tov_trials"])]
        else:tr=[dict(r,y=r[target]) for r in train];te=[dict(r,y=r[target]) for r in test]
        if not tr or not te:continue
        for model in ("BASE","PDI"):
            xf=lambda r:r["base"]+(r["seq"] if model=="PDI" else [])
            if target=="points":f=make_pipeline(StandardScaler(),Ridge(alpha=50))
            else:f=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
            try:
                f.fit([xf(r) for r in tr],[r["y"] for r in tr])
                y=[r["y"] for r in te];p=f.predict([xf(r) for r in te]) if target=="points" else f.predict_proba([xf(r) for r in te])[:,1]
                metrics.append(dict(target=target,model=model,train=len(tr),test=len(te),mae=float(mean_absolute_error(y,p)) if target=="points" else None,brier=float(brier_score_loss(y,p)) if target!="points" else None,logloss=float(log_loss(y,p,labels=[0,1])) if target!="points" else None))
            except Exception as e:failures.append(dict(target=target,model=model,error=repr(e)))
    # Save prepared features and outcomes for repeatability, no market information.
    pd.DataFrame(case).to_json(OUT/"pregame_cases.jsonl",orient="records",lines=True)
counter=collections.Counter()
for y,k,v,n in mechanisms:counter[(y,k,v)]+=n
summary=dict(retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),manifest=manifest,qa=summaries,metrics=metrics,mechanisms=[dict(year=y,kind=k,event=v,n=n) for (y,k,v),n in counter.items()],errors=failures,diagnostic=diagnostic,scope="2026-27 through Dec2 NCAA source only; no independent champion or full detector certification")
(OUT/"summary.json").write_text(json.dumps(summary,indent=2,default=str))
print(json.dumps({k:summary[k] for k in ("qa","metrics","errors")},default=str))
