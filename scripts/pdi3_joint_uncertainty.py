import json,hashlib,collections,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import ndtr
O=Path("pdi3_results");O.mkdir(exist_ok=True)
def loc(root,name):
    a=list(Path(root).rglob(name));assert len(a)==1,(root,name,len(a));return a[0]
def model(x,y,alpha=50):return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y)
def clip(x,a,b):return np.clip(x,a,b)
def norm(x):return x/x.sum()
def safe(x):return float(x) if np.isfinite(x) else None
def ci(dates,delta):
    a=pd.DataFrame({"d":dates,"v":delta}).groupby("d").v.agg(["sum","count"]).to_numpy();rng=np.random.default_rng(310)
    i=rng.integers(0,len(a),(1000,len(a)));v=a[i].sum(axis=1);return np.quantile(v[:,0]/v[:,1],[.025,.975]).tolist()
# independent parser diagnostic: preserve PDI2 exact event rules, patch score changes
# attached to nonshot administrative rows only when currently pending matching ownership.
# Compare on same fixed 300 games/year and separate next 100 hash-ranked games.
import ast
tree=ast.parse(Path("scripts/pdi2_sequence_sim.py").read_text())
keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("clean","num","reconstruct")]
ns={"pd":pd,"collections":collections};exec(compile(ast.Module(body=keep,type_ignores=[]),"<pdi2_parser>","exec"),ns)
old=ns["reconstruct"]
source=ast.get_source_segment(Path("scripts/pdi2_sequence_sim.py").read_text(),keep[-1])
# No assignment from provider possession labels. Resolve score updates attributed to current offense;
# disallow adding points twice by using score increments, not shot value.
patched=source.replace("elif inc:\n            # Keep score discrepancy visible, not repaired by the reference.\n            flags[\"unallocated_points\"]+=inc","elif inc:\n            if scoring==team and team is not None:\n                pts+=inc;flags['attached_nonshot_score']+=inc\n            else:flags['unallocated_points']+=inc")
assert patched!=source
exec(patched,ns);new=ns["reconstruct"]
qa=[];data=[];detail=[]
def corr(a,b):return safe(np.corrcoef(a,b)[0,1])
for root,years in (("historical",(2025,2026)),("current",(2027,))):
    s=json.loads(loc(root,"summary.json").read_text())
    for x in s["manifest"]:assert hashlib.file_digest(loc(root,f"ncaa_mbb_{x['kind']}_{x['season']}.parquet").open("rb"),"sha256").hexdigest()==x["sha256"]
    gt=pd.read_csv(loc(root,"team_game.csv"),dtype={"contest":str})
    gt["date"]=pd.to_datetime(gt.date,format="mixed").dt.strftime("%Y-%m-%d")
    for yr in years:
        g=gt[gt.year==yr].copy();ids=set(g.contest);assert yr!=2027 or g.date.max()<="2026-12-02"
        p=pd.read_parquet(loc(root,f"ncaa_mbb_possessions_{yr}.parquet"),columns=["contest_id","period","poss_num","poss_team_espn_team_id","pts","is_transition"])
        p["contest"]=p.contest_id.astype(str);p=p[p.contest.isin(ids)].copy();p["team"]=pd.to_numeric(p.poss_team_espn_team_id,errors="coerce").astype(int)
        p["trans"]=p.is_transition.astype(int);p["bucket"]=np.minimum(p.pts.astype(int),4)
        p=p.merge(g[["contest","team","opp","date","home","points","espn_game_id"]],on=["contest","team"],validate="many_to_one")
        order=sorted(ids,key=lambda v:hashlib.sha256((str(yr)+":"+v).encode()).hexdigest())[:400];subset=set(order);rank={v:i for i,v in enumerate(order)}
        cc=["contest_id","period","clock","event_team_espn_team_id","event_type","event_result","shot_value","home_score","away_score","ft_number","ft_attempts"]
        raw=pd.read_parquet(loc(root,f"ncaa_mbb_pbp_{yr}.parquet"),columns=cc);raw=raw[raw.contest_id.astype(str).isin(subset)]
        refs={k:[(int(v.period),int(v.team),int(v.pts)) for v in z.sort_values(["period","poss_num"],kind="stable").itertuples()] for k,z in p[p.contest.isin(subset)].groupby("contest")}
        games={k:z for k,z in g[g.contest.isin(subset)].groupby("contest")}
        counters=collections.defaultdict(collections.Counter)
        for gid,rg in raw.groupby("contest_id",sort=False):
            gid=str(gid);gg=games[gid];h=int(gg[gg.home.eq(1)].team.iloc[0]);a=int(gg[gg.home.eq(0)].team.iloc[0]);actual=dict(zip(gg.team,gg.points));ref=refs[gid];ev=list(rg.itertuples(index=False))
            for name,fn in (("PDI2",old),("PDI3_PATCH",new)):
                rec,flags=fn(ev,h,a);rr=[(int(x[0]),int(x[3]),int(x[4])) for x in rec];score={t:sum(x[4] for x in rec if x[3]==t) for t in actual}
                prev=list(range(len(ref)+1))
                for i,v in enumerate(rr,1):
                    now=[i]
                    for j,w in enumerate(ref,1):now.append(min(now[-1]+1,prev[j]+1,prev[j-1]+(v!=w)))
                    prev=now
                k=(yr,"ORIGINAL300" if rank[gid]<300 else "NEXT100",name);z=counters[k];z.update(dict(games=1,score_exact=int(score==actual),count_exact=int(len(rr)==len(ref)),sequence_exact=int(rr==ref),edit=prev[-1],ref=len(ref),inferred=len(rr),unallocated=flags.get("unallocated_points",0)))
                detail.append(dict(year=yr,contest=gid,cohort=k[1],model=name,score_exact=score==actual,edit=prev[-1],source_n=len(ref),inferred_n=len(rr),flags=dict(flags)))
        for k,z in counters.items():qa.append(dict(year=k[0],cohort=k[1],model=k[2],**dict(z)))
        # actual categorical counts, transition and scoring opportunity types
        ag=p.groupby(["contest","team","trans","bucket"]).size().unstack(["trans","bucket"],fill_value=0).reindex(columns=pd.MultiIndex.from_product([[0,1],range(5)]),fill_value=0)
        for r in g.itertuples():
            if (r.contest,r.team) not in ag.index:continue
            bins=ag.loc[(r.contest,r.team)].to_numpy(dtype=float).reshape(2,5)
            data.append(dict(year=yr,contest=r.contest,team=int(r.team),opp=int(r.opp),date=r.date,home=int(r.home),espn_id=int(r.espn_game_id) if pd.notna(r.espn_game_id) else None,pts=int(r.points),n=int(bins.sum()),bins=bins))
# Paired feature generation, date block. Use only prior games, no odds. 
cases=[];prior=np.array([[.50,.07,.29,.13,.01],[.40,.06,.32,.20,.02]])*15
for yr in (2025,2026,2027):
    groups=collections.defaultdict(list)
    for r in data:
        if r["year"]==yr:groups[r["contest"]].append(r)
    days=collections.defaultdict(list)
    for z in groups.values():
        if len(z)==2 and z[0]["home"]!=z[1]["home"]:days[z[0]["date"]].append(sorted(z,key=lambda r:-r["home"]))
    H=collections.defaultdict(list);D=collections.defaultdict(list)
    for day,gs in sorted(days.items()):
        for h,a in gs:
            f=[]
            for r in (h,a):
                aa=H[r["team"]];bb=D[r["opp"]]
                if min(len(aa),len(bb))<3:break
                own=np.sum([v["bins"] for v in aa],axis=0)+prior;opp=np.sum([v["bins"] for v in bb],axis=0)+prior
                mix=norm((own/own.sum()+opp/opp.sum()).ravel()).reshape(2,5);q=mix.sum(axis=0);tr=mix[1].sum()
                mean=lambda z,k:np.mean([v[k] for v in z])
                std=lambda z,k:np.std([v[k] for v in z])
                ppp=lambda z:np.array([v["pts"]/v["n"] for v in z])
                xo=[mean(aa,"n"),mean(bb,"n"),std(aa,"n"),std(bb,"n"),mean(aa,"pts"),mean(bb,"pts"),ppp(aa).mean(),ppp(bb).mean(),ppp(aa).std(),ppp(bb).std(),tr,np.dot(q,np.arange(5)),q[0],np.log1p(len(aa)),np.log1p(len(bb)),r["home"]]
                f.append(dict(r,x=xo,q=q,mix=mix,tr=tr,exp_n=(mean(aa,"n")+mean(bb,"n"))/2,exp_ppp=np.dot(q,np.arange(5)),own_n=len(aa),opp_n=len(bb)))
            if len(f)==2:
                h1,a1=f;cases.append(dict(year=yr,contest=h["contest"],date=day,h=h1,a=a1,x=np.r_[h1["x"],a1["x"]],pace=(h["n"]+a["n"])/2))
        for h,a in gs:
            for r in (h,a):H[r["team"]].append(r);D[r["opp"]].append(r)
# Chronological train/cal split 2024-25; transfer entirely later seasons.
tr=[r for r in cases if r["year"]==2025 and r["date"]<="2025-01-15"];cal=[r for r in cases if r["year"]==2025 and r["date"]>"2025-01-15"]
X=np.array([r["x"] for r in tr]);pace=model(X,[r["pace"] for r in tr])
sides=lambda rows:[r[k] for r in rows for k in ("h","a")]
st=sides(tr);SX=np.array([r["x"] for r in st])
# Predict transition share and conditional score bucket probabilities with smoothed ridge on log ratios.
# Counts are labels; previous game histories are features. Nonnegative normalization.
trans=model(SX,[r["bins"][1].sum()/r["n"] for r in st])
qmodel=model(SX,np.array([np.log((r["bins"].ravel()+.5)/(r["n"]+5)) for r in st]))
pppmodel=model(SX,[r["pts"]/r["n"] for r in st])
def pred(rows):
    out=[]
    for r,pn in zip(rows,pace.predict([r["x"] for r in rows])):
        z=[r["h"],r["a"]];xx=[v["x"] for v in z];t=clip(trans.predict(xx),.01,.65);pr=qmodel.predict(xx);pr=np.exp(pr-pr.max(axis=1,keepdims=True)).reshape(2,2,5);pr/=pr.sum(axis=2,keepdims=True)
        q=np.array([(1-t[j])*pr[j,0]+t[j]*pr[j,1] for j in range(2)]);m=clip(pppmodel.predict(xx),.45,1.65)
        # use calibrated mean model separately; bucket distributions not forced to same mean
        out.append(dict(r,pn=float(clip(pn,45,95)),ptrans=t,q=q,mu=m))
    return out
pc=pred(cal);res=np.array([[r["pace"]-r["pn"],r["h"]["pts"]/r["h"]["n"]-r["mu"][0],r["a"]["pts"]/r["a"]["n"]-r["mu"][1]] for r in pc])
# game-level PPP residual covariance includes possession sampling noise. Approximate deconvolution:
# subtract expected multinomial variance/n on diagonal; project latent covariance to PSD.
v=np.array([[(np.dot(r["q"][j],np.arange(5)**2)-np.dot(r["q"][j],np.arange(5))**2)/r[k]["n"] for j,k in enumerate(("h","a"))] for r in pc])
C=np.cov(res,rowvar=False);latent=C.copy();latent[1,1]-=v[:,0].mean();latent[2,2]-=v[:,1].mean();eig,U=np.linalg.eigh(latent);latent=(U*np.maximum(eig,1e-6))@U.T
# Variance challenger: predict squared latent PPP residual conditional on pregame features, shrink toward global variance.
vv=[]
for j,k in enumerate(("h","a")):
    vv.append(model([r[k]["x"] for r in pc],np.maximum(0,res[:,j+1]**2-v[:,j]),alpha=200))
# Fixed calibration residual vectors for empirical paired scores, shared pace and joint PPP.
cal_score=np.array([[r[k]["pts"]-r["pn"]*r["mu"][j] for j,k in enumerate(("h","a"))] for r in pc])
# simulation deterministic per game, same common random numbers for variants.
# Gaussian approximation to multinomial possession randomness; not exact categorical simulation.
metrics=[];ledger=[];diag=[];scores=[];comparisons=[]
for yr in (2026,2027):
    test=pred([r for r in cases if r["year"]==yr]);n=len(test);rng=np.random.default_rng(310+yr);draws=2048
    pn=np.array([r["pn"] for r in test]);ap=np.array([r["pace"] for r in test]);mu=np.array([r["mu"] for r in test]);actual=np.array([[r[k]["pts"] for k in ("h","a")] for r in test]);at=np.array([[r[k]["bins"][1].sum()/r[k]["n"] for k in ("h","a")] for r in test]);actq=np.array([[(r[k]["bins"].sum(axis=0)/r[k]["n"]) for k in ("h","a")] for r in test]);pq=np.array([r["q"] for r in test]);pt=np.array([r["ptrans"] for r in test]);baseq=np.array([[r[k]["q"] for k in ("h","a")] for r in test]);bt=np.array([[r[k]["tr"] for k in ("h","a")] for r in test]);rawpace=np.array([(r["h"]["exp_n"]+r["a"]["exp_n"])/2 for r in test])
    diag.append(dict(year=yr,n=n,pace_raw_mae=np.abs(ap-rawpace).mean(),pace_model_mae=np.abs(ap-pn).mean(),pace_resid_sd=np.std(ap-pn),transition_raw_mae=np.abs(at-bt).mean(),transition_model_mae=np.abs(at-pt).mean(),bucket_raw_crossentropy=-np.mean(np.sum(actq*np.log(np.maximum(baseq,1e-8)),axis=2)),bucket_model_crossentropy=-np.mean(np.sum(actq*np.log(np.maximum(pq,1e-8)),axis=2)),actual_score_corr=corr(actual[:,0],actual[:,1]),score_resid_corr=corr((actual-pn[:,None]*mu)[:,0],(actual-pn[:,None]*mu)[:,1]),pace_ppp_home_corr=corr(ap-pn,np.array([r["h"]["pts"]/r["h"]["n"] for r in test])-mu[:,0]),pace_ppp_away_corr=corr(ap-pn,np.array([r["a"]["pts"]/r["a"]["n"] for r in test])-mu[:,1])))
    outputs=collections.defaultdict(list)
    for i,r in enumerate(test):
        z=rng.standard_normal((draws,5));q=r["q"];var=np.maximum(.05,q@np.arange(5)**2-(q@np.arange(5))**2)
        base=r["pn"]*r["mu"];ix=rng.integers(0,len(cal_score),draws)
        sims={"EMPIRICAL_JOINT":base+cal_score[ix],"EMPIRICAL_INDEPENDENT":base+np.c_[cal_score[ix,0],cal_score[rng.integers(0,len(cal_score),draws),1]]}
        # use Gaussian CLT for per-possession variability, separate latent uncertainty from random possession outcomes
        sims["FIXED_IID"]=base+z[:,3:5]*np.sqrt(r["pn"]*var)
        for name,cv in (("SHARED_PACE_ONLY",np.diag([latent[0,0],0,0])),("JOINT_LATENT",latent),("JOINT_HETERO",latent)):
            cv=cv.copy()
            if name=="JOINT_HETERO":
                target=np.array([max(.00001,float(vv[j].predict([r[k]["x"]])[0])) for j,k in enumerate(("h","a"))]);target=.5*target+.5*np.diag(latent)[1:]
                scale=np.r_[1,np.sqrt(clip(target/np.diag(latent)[1:],.25,4))];cv=cv*scale[:,None]*scale[None,:]
            e,U=np.linalg.eigh(cv);L=U@np.diag(np.sqrt(np.maximum(e,0)));shock=z[:,:3]@L.T;ps=clip(r["pn"]+shock[:,0],40,100);eff=clip(r["mu"]+shock[:,1:],.25,2.0)
            sims[name]=ps[:,None]*eff+z[:,3:5]*np.sqrt(ps[:,None]*var)
        for name,sim in sims.items():
            sim=np.maximum(0,np.rint(sim));mean=sim.mean(axis=0);marg=sim[:,0]-sim[:,1];total=sim.sum(axis=1);fav=0 if base[0]>=base[1] else 1;dog=1-fav
            row=dict(year=yr,game_id=r["h"]["espn_id"],contest=r["contest"],date=r["date"],home=r["h"]["team"],away=r["a"]["team"],actual_h=int(actual[i,0]),actual_a=int(actual[i,1]),model=name,mean_h=mean[0],mean_a=mean[1],h_q10=np.quantile(sim[:,0],.1),a_q10=np.quantile(sim[:,1],.1),h_q20=np.quantile(sim[:,0],.2),a_q20=np.quantile(sim[:,1],.2),h_p60=np.mean(sim[:,0]<=60),a_p60=np.mean(sim[:,1]<=60),p_home=np.mean(marg>0)+.5*np.mean(marg==0),margin_q10=np.quantile(marg,.1),margin_q90=np.quantile(marg,.9),total_q10=np.quantile(total,.1),total_q90=np.quantile(total,.9),p_fav25=np.mean((sim[:,fav]-sim[:,dog])>=25),favorite="H" if fav==0 else "A",p_joint_fav_excess_dog_short=np.mean((sim[:,fav]>=base[fav]+5)&(sim[:,dog]<=base[dog]-10)),base_h=base[0],base_a=base[1],sim_score_corr=corr(sim[:,0],sim[:,1]))
            outputs[name].append(row)
            if yr==2027:ledger.append(row)
    for name,rows in outputs.items():
        d=pd.DataFrame(rows);h=d.actual_h.to_numpy();a=d.actual_a.to_numpy();mh=d.mean_h.to_numpy();ma=d.mean_a.to_numpy();m=h-a;t=h+a
        y=np.r_[h,a];q10=np.r_[d.h_q10,d.a_q10];q20=np.r_[d.h_q20,d.a_q20];p60=np.r_[d.h_p60,d.a_p60]
        p=d.p_home.to_numpy();fm=np.where(d.favorite.eq("H"),m,-m)
        pin=lambda y,q,k:np.mean((y-q)*(k-(y<q)))
        metrics.append(dict(year=yr,model=name,n=len(d),margin_mae=np.abs(m-mh+ma).mean(),total_mae=np.abs(t-mh-ma).mean(),win_acc=np.mean((mh>ma)==(h>a)),win_brier=np.mean((p-(h>a))**2),p25_brier=np.mean((d.p_fav25-(fm>=25))**2),q10_loss=pin(y,q10,.1),q20_loss=pin(y,q20,.2),q10_cover=np.mean(y<=q10),q20_cover=np.mean(y<=q20),p60_brier=np.mean((p60-(y<=60))**2),margin80_cover=np.mean((m>=d.margin_q10)&(m<=d.margin_q90)),total80_cover=np.mean((t>=d.total_q10)&(t<=d.total_q90)),mean_margin80_width=np.mean(d.margin_q90-d.margin_q10),mean_total80_width=np.mean(d.total_q90-d.total_q10),mean_sim_corr=d.sim_score_corr.mean()))
    base=pd.DataFrame(outputs["EMPIRICAL_JOINT"])
    for name,rr in outputs.items():
        if name=="EMPIRICAL_JOINT":continue
        z=pd.DataFrame(rr);err=lambda d:np.abs(d.actual_h-d.actual_a-d.mean_h+d.mean_a).to_numpy();delta=err(z)-err(base)
        comparisons.append(dict(year=yr,model=name,delta_margin_mae=delta.mean(),date_bootstrap_ci=ci(z.date,delta)))
# Save artifacts, compact results and current game vectors
for name,rows in (("boundary_cases",detail),("current_cases",ledger)):pd.DataFrame(rows).to_json(O/(name+".jsonl"),orient="records",lines=True)
resout=dict(boundary=qa,train_games=len(tr),cal_games=len(cal),cal_dates=len(set(r["date"] for r in cal)),diagnostics=diag,metrics=metrics,comparisons=comparisons,cal_cov=C.tolist(),latent_cov=latent.tolist(),mean_possession_sampling_variance=v.mean(axis=0).tolist(),cal_residual_mean=res.mean(axis=0).tolist(),limits="Source-defined possessions, independent parser patch not certified. Fixed train/cal cutoff 2025-01-15, season-reset prior-date histories. Gaussian approximation to categorical possession randomness; covariance subtraction approximate not identified parameter uncertainty. Historical D1/vintage uncertified; no exact champion, no prospective test.")
(O/"summary.json").write_text(json.dumps(resout,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
print(json.dumps(resout,default=str))
