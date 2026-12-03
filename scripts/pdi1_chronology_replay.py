import json,hashlib,collections
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error,brier_score_loss,log_loss
OUT=Path("pdi1_chronology_results");OUT.mkdir(exist_ok=True)
HROOT=Path("historical");CROOT=Path("current")
qa=[];shotqa=[];seq=[];droughts=[];profiles=[];all_rows=[]
def loc(root,name):
    found=list(root.rglob(name))
    if len(found)!=1:raise ValueError(f"{name}: expected one file, got {len(found)}")
    return found[0]
for root in (HROOT,CROOT):
    src=json.loads(loc(root,"summary.json").read_text())
    for item in src["manifest"]:
        f=loc(root,f"ncaa_mbb_{item['kind']}_{item['season']}.parquet")
        got=hashlib.file_digest(f.open("rb"),"sha256").hexdigest()
        assert got==item["sha256"],f"hash mismatch {f}"
    df=pd.read_csv(loc(root,"team_game.csv"),dtype={"contest":str})
    df["date"]=pd.to_datetime(df.date,format="mixed",errors="raise").dt.strftime("%Y-%m-%d")
    assert not df.duplicated(["year","contest","team"]).any()
    for year,d in df.groupby("year"):
        assert d.date.min()>=f"{year-1}-10-01" and d.date.max()<=f"{year}-06-30" if year!=2027 else d.date.max()<="2026-12-02"
        assert (d.groupby("contest").size()==2).all()
        qa.append(dict(year=int(year),sides=len(d),games=d.contest.nunique(),first=d.date.min(),last=d.date.max(),archive_hashes_pass=True))
        all_rows.append(d.copy())
df=pd.concat(all_rows,ignore_index=True)
shotrows=[];game_extra=[]
# Recompute explicit source-coded turnover and steal end recovery, and censor-aware droughts.
for year,games in df.groupby("year"):
    root=CROOT if year==2027 else HROOT
    ids=set(games.contest)
    a=pd.read_parquet(loc(root,f"ncaa_mbb_possessions_{year}.parquet"),columns=["contest_id","period","poss_num","poss_team_espn_team_id","pts","last_event_type","first_shot_type"])
    a=a[a.contest_id.astype(str).isin(ids)].copy()
    a["contest"]=a.contest_id.astype(str);a["team"]=pd.to_numeric(a.poss_team_espn_team_id,errors="coerce").astype("Int64")
    a=a.sort_values(["contest","team","period","poss_num"],kind="stable")
    group=["contest","team","period"];a["scored"]=(a.pts>0).astype(int);a["prev_end"]=a.groupby(group,sort=False).last_event_type.shift();a["prev_score"]=a.groupby(group,sort=False).scored.shift()
    for typ in ("Turnover","Steal","Defensive Rebound"):
        z=a[a.prev_end.eq(typ)]
        seq.append(dict(year=int(year),previous_end=typ,n=len(z),recovery=float(z.scored.mean())))
    # Compute within-half zero-run duration and right censoring, not elapsed seconds.
    rr=[]
    for _,x in a.groupby(group,sort=False):
        run=0
        for p in x.scored:
            if p==0:run+=1
            elif run:rr.append((run,False));run=0
        if run:rr.append((run,True))
    surv=1.
    for k in range(1,13):
        risk=sum(l>=k for l,c in rr);events=sum(l==k and not c for l,c in rr)
        droughts.append(dict(year=int(year),length=k,p_run_ge=surv,at_risk=risk,completed_at=events,censored_at=sum(l==k and c for l,c in rr)))
        if risk:surv*=1-events/risk
    # Game-level explicit turnover + steal categories separately, no forced attribution.
    z=a.assign(tovtrial=a.prev_end.eq("Turnover").astype(int),stealtrial=a.prev_end.eq("Steal").astype(int))
    z["tovsuccess"]=z.tovtrial*z.scored;z["stealsuccess"]=z.stealtrial*z.scored
    ext=z.groupby(["contest","team"],as_index=False).agg(tovtrial=("tovtrial","sum"),tovsuccess=("tovsuccess","sum"),stealtrial=("stealtrial","sum"),stealsuccess=("stealsuccess","sum"))
    ext["year"]=int(year);game_extra.append(ext)
    # Shot opportunity vs realized conversion. Require made/missed, value 1/2/3,
    # credited offense team, and exact sum of made points to the score.
    p=pd.read_parquet(loc(root,f"ncaa_mbb_pbp_{year}.parquet"),columns=["contest_id","event_team_espn_team_id","event_type","event_result","shot_value","is_transition"])
    p=p[p.contest_id.astype(str).isin(ids)].copy()
    p["contest"]=p.contest_id.astype(str);p["team"]=pd.to_numeric(p.event_team_espn_team_id,errors="coerce").astype("Int64")
    p["value"]=pd.to_numeric(p.shot_value,errors="coerce")
    p["result"]=p.event_result.astype(str).str.lower()
    p=p[p.value.isin([1,2,3]) & p.result.isin(["made","missed"]) & p.team.notna() & p.event_type.notna() & p.is_transition.notna()].copy()
    p["made"]=p.result.eq("made").astype(int);p["points"]=p.value*p.made
    p["transition"]=p.is_transition.astype(int)
    p["type"]=p.event_type.astype(str)
    s=p.groupby(["contest","team"],as_index=False).points.sum().merge(games[["contest","team","points","date","poss"]],on=["contest","team"],suffixes=("_shots","_score"))
    s=s[s.points_shots.eq(s.points_score)]
    # Keep both sides so a partial score reconstruction cannot enter the shot test.
    s=s[s.contest.isin(s.groupby("contest").size().loc[lambda x:x==2].index)]
    p=p.merge(s[["contest","team","date","poss"]],on=["contest","team"],how="inner")
    c=p.groupby(["contest","team","date","poss","value","type","transition"],as_index=False).agg(attempts=("made","size"),makes=("made","sum"))
    c["year"]=int(year);shotrows.append(c)
    shotqa.append(dict(year=int(year),validated_game_sides=len(games),shot_score_matched_sides=len(s),shot_attempts=len(p),event_types=sorted(p.type.unique())))
df=df.merge(pd.concat(game_extra,ignore_index=True),on=["year","contest","team"],how="left",validate="one_to_one")
shots=pd.concat(shotrows,ignore_index=True)
# Fixed, interpretable shot-type x transition conversion model, fitted only to previous
# dates during development and to all 2024-25 for both later seasons.
shot_pred=[];hist=collections.defaultdict(lambda:[0,0])
def predict_group(g,history):
    g=g.copy()
    pri={1:.72,2:.5,3:.34}
    g["q"]=[(history[(int(v),t,int(tr))][0]+30*pri[int(v)])/(history[(int(v),t,int(tr))][1]+30) for v,t,tr in zip(g.value,g.type,g.transition)]
    g["expected"]=g.attempts*g.value*g.q;g["actual"]=g.makes*g.value
    return g
for day,g in shots[shots.year==2025].groupby("date",sort=True):
    shot_pred.append(predict_group(g,hist))
    for r in g.itertuples():z=hist[(int(r.value),r.type,int(r.transition))];z[0]+=int(r.makes);z[1]+=int(r.attempts)
for year in (2026,2027):shot_pred.append(predict_group(shots[shots.year==year],hist))
sh=pd.concat(shot_pred,ignore_index=True).groupby(["year","contest","team"],as_index=False).agg(exp_shot=("expected","sum"),actual_shot=("actual","sum"),attempts=("attempts","sum"))
sh["conv_resid"]=sh.actual_shot-sh.exp_shot
df=df.merge(sh,on=["year","contest","team"],how="left",validate="one_to_one")
shotdecomp=[]
for year,g in df[df.exp_shot.notna()].groupby("year"):
    e=100*g.exp_shot/g.poss;v=100*g.conv_resid/g.poss
    shotdecomp.append(dict(year=int(year),n=len(g),expected_pts_per100=float(e.mean()),conversion_residual_per100=float(v.mean()),expected_sd=float(e.std(ddof=0)),conversion_sd=float(v.std(ddof=0)),covariance=float(np.cov(e,v,ddof=0)[0,1]),actual_sd=float((e+v).std(ddof=0))))
# Season-reset, strictly previous date team and opponent profiles.
cases=[]
for year,games in df.groupby("year"):
    H=collections.defaultdict(list);D=collections.defaultdict(list)
    for date,g in games.sort_values("date").groupby("date",sort=True):
        for r in g.to_dict("records"):
            a,b=H[r["team"]],D[r["opp"]]
            if min(len(a),len(b))<3:continue
            def m(rows,k):return float(np.mean([x[k] for x in rows]))
            def sm(rows,num,den):return (sum(x[num] for x in rows)+5*.48)/(sum(x[den] for x in rows)+5)
            base=[m(a,"points"),m(b,"points"),m(a,"poss"),m(b,"poss"),r["home"]]
            pdi=[m(a,"empty"),m(b,"empty"),m(a,"tov"),m(b,"tov"),m(a,"maxrun"),m(b,"maxrun"),m(a,"h2_ppp")-m(a,"h1_ppp"),m(b,"h2_ppp")-m(b,"h1_ppp"),m(a,"no_shot"),m(b,"no_shot"),m(a,"trans"),m(b,"trans"),sm(a,"tovsuccess","tovtrial"),sm(b,"tovsuccess","tovtrial"),sm(a,"stealsuccess","stealtrial"),sm(b,"stealsuccess","stealtrial")]
            aa=[v for v in a if pd.notna(v["exp_shot"])];bb=[v for v in b if pd.notna(v["exp_shot"])]
            shot=None
            if len(aa)>=3 and len(bb)>=3:
                shot=[m(aa,"exp_shot"),m(bb,"exp_shot"),m(aa,"conv_resid"),m(bb,"conv_resid"),m(aa,"attempts"),m(bb,"attempts")]
            cases.append(dict(year=int(year),date=date,contest=r["contest"],team=r["team"],opp=r["opp"],base=base,pdi=pdi,shot=shot,points=r["points"],drought=int(r["maxrun"]>=5),decline=int(r["h2_ppp"]<=r["h1_ppp"]-.15),tovtrial=r["tovtrial"],tovsuccess=r["tovsuccess"],stealtrial=r["stealtrial"],stealsuccess=r["stealsuccess"]))
        for r in g.to_dict("records"):H[r["team"]].append(r);D[r["opp"]].append(r)
    if year==2027:
        for team,rows in H.items():
            d=D[team];profiles.append(dict(team=int(team),n=len(rows),empty_off=float(np.mean([x["empty"] for x in rows])),empty_allowed=float(np.mean([x["empty"] for x in d])),maxrun_off=float(np.mean([x["maxrun"] for x in rows])),maxrun_allowed=float(np.mean([x["maxrun"] for x in d])),tov_recover=(sum(x["tovsuccess"] for x in rows)+2.4)/(sum(x["tovtrial"] for x in rows)+5),steal_recover=(sum(x["stealsuccess"] for x in rows)+2.4)/(sum(x["stealtrial"] for x in rows)+5)))
metrics=[];coeff=[]
train=[r for r in cases if r["year"]==2025]
for year in (2026,2027):
    test=[r for r in cases if r["year"]==year]
    for target in ("points","drought","decline","tov_recovery","steal_recovery"):
        for cohort in ("ALL","SHOT_MATURE"):
            tr=train if cohort=="ALL" else [r for r in train if r["shot"] is not None]
            te=test if cohort=="ALL" else [r for r in test if r["shot"] is not None]
            if target.endswith("recovery") and cohort=="SHOT_MATURE":continue
            if not tr or not te:continue
            for model in ("CONTROL","PDI","PDI_SHOT") if cohort=="SHOT_MATURE" else ("CONTROL","PDI"):
                xf=lambda r:r["base"]+(r["pdi"] if model!="CONTROL" else [])+(r["shot"] if model=="PDI_SHOT" else [])
                if target.endswith("recovery"):
                    prefix=target.split("_")[0];trial=prefix+"trial";succ=prefix+"success"
                    def expand(rr):
                        return [(r,y,w) for r in rr for y,w in ((1,r[succ]),(0,r[trial]-r[succ])) if w>0]
                    train2=expand(tr);test2=expand(te)
                    X=[xf(r) for r,y,w in train2];y=[y for r,y,w in train2];w=[w for r,y,w in train2]
                    Xt=[xf(r) for r,y,w in test2];yt=[y for r,y,w in test2];wt=[w for r,y,w in test2]
                else:
                    X=[xf(r) for r in tr];y=[r[target] for r in tr];w=None
                    Xt=[xf(r) for r in te];yt=[r[target] for r in te];wt=None
                if not X or not Xt:continue
                if target=="points":
                    f=make_pipeline(StandardScaler(),Ridge(alpha=50));f.fit(X,y);p=f.predict(Xt)
                    metrics.append(dict(year=year,cohort=cohort,target=target,model=model,train_n=len(tr),test_n=len(te),mae=float(mean_absolute_error(yt,p))))
                else:
                    f=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
                    kw={"logisticregression__sample_weight":w} if w is not None else {}
                    f.fit(X,y,**kw);p=f.predict_proba(Xt)[:,1]
                    metrics.append(dict(year=year,cohort=cohort,target=target,model=model,train_n=int(sum(w)) if w is not None else len(tr),test_n=int(sum(wt)) if wt is not None else len(te),brier=float(brier_score_loss(yt,p,sample_weight=wt)),logloss=float(log_loss(yt,p,sample_weight=wt,labels=[0,1]))))
                sc=f.steps[0][1];est=f.steps[1][1]
                if year==2026:coeff.append(dict(cohort=cohort,target=target,model=model,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=np.asarray(est.coef_).reshape(-1).tolist(),intercept=np.asarray(est.intercept_).reshape(-1).tolist()))
pd.DataFrame(cases).to_json(OUT/"chronological_cases.jsonl",orient="records",lines=True)
pd.DataFrame(profiles).to_csv(OUT/"current_profiles.csv",index=False)
summary=dict(qa=qa,shotqa=shotqa,shotdecomp=shotdecomp,recovery=seq,drought_survival=droughts,metrics=metrics,coefficients=coeff,profiles=len(profiles),limits="Source-defined possessions; score reconciliation not independent boundary detector. Historical D1 eligibility not certified. Shot type/transition expectation is not tracking shot quality. Recovery categories are source last-event labels. Train 2024-25 only with ISO date-blocked histories; later seasons previously consumed.")
(OUT/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps({k:summary[k] for k in ["qa","shotqa","shotdecomp","recovery","metrics"]}))
