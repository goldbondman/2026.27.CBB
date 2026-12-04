import json,hashlib,collections,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import log_loss
O=Path("pdi4_results");O.mkdir(exist_ok=True)
def loc(root,name):
    a=list(Path(root).rglob(name));assert len(a)==1,(root,name,len(a));return a[0]
def fit(X,y,w=None,alpha=50):
    f=make_pipeline(StandardScaler(),Ridge(alpha=alpha));f.fit(X,y,**({"ridge__sample_weight":w} if w is not None else {}));return f
def avg(a):return float(np.mean(a))
def norm(a):return a/a.sum()
def pin(y,q,t):return np.mean((y-q)*(t-(y<q)))
def ci(ds,d):
    g=pd.DataFrame({"d":ds,"v":d}).groupby("d").v.agg(["sum","count"]).to_numpy();rng=np.random.default_rng(431)
    b=g[rng.integers(0,len(g),(1000,len(g)))].sum(axis=1);return np.quantile(b[:,0]/b[:,1],[.025,.975]).tolist()
cats=["STEAL_TAG","TURNOVER_TAG","DREB","OTHER"]
data=[];desc=[];links=[];shotqa=[]
# Start tags are provider labels; separately certify linkage to preceding opposing possession
# on the ordered sequence. No assertion of dead-ball type from an untagged turnover.
for root,years in (("historical",(2025,2026)),("current",(2027,))):
    s=json.loads(loc(root,"summary.json").read_text())
    for x in s["manifest"]:assert hashlib.file_digest(loc(root,f"ncaa_mbb_{x['kind']}_{x['season']}.parquet").open("rb"),"sha256").hexdigest()==x["sha256"]
    gt=pd.read_csv(loc(root,"team_game.csv"),dtype={"contest":str});gt["date"]=pd.to_datetime(gt.date,format="mixed").dt.strftime("%Y-%m-%d")
    for yr in years:
        g=gt[gt.year.eq(yr)].copy();ids=set(g.contest);assert yr!=2027 or g.date.max()<="2026-12-02"
        p=pd.read_parquet(loc(root,f"ncaa_mbb_possessions_{yr}.parquet"),columns=["contest_id","period","poss_num","poss_team_espn_team_id","pts","is_transition","start_event_type","last_event_type","first_shot_type"])
        p["contest"]=p.contest_id.astype(str);p=p[p.contest.isin(ids)].copy();p["team"]=pd.to_numeric(p.poss_team_espn_team_id).astype(int)
        p=p.merge(g[["contest","team","opp","date","home","points","espn_game_id"]],on=["contest","team"],validate="many_to_one")
        p=p.sort_values(["contest","period","poss_num"],kind="stable")
        grp=p.groupby(["contest","period"],sort=False);p["prev_team"]=grp.team.shift();p["prev_end"]=grp.last_event_type.shift()
        p["category"]=np.select([p.start_event_type.eq("Steal"),p.start_event_type.eq("Turnover"),p.start_event_type.eq("Defensive Rebound")],cats[:3],default="OTHER")
        p["tag_agree"]=(p.prev_team.eq(p.opp)&p.prev_end.eq(p.start_event_type))
        p["trans"]=p.is_transition.astype(int);p["shot"]=p.first_shot_type.notna().astype(int)
        for c in cats:
            z=p[p.category.eq(c)];desc.append(dict(year=yr,category=c,n=len(z),transition=avg(z.trans),ppp=avg(z.pts),shot_access=avg(z.shot),link_n=int(z.tag_agree.sum()),link_rate=avg(z.tag_agree)))
        # Raw event turnover taxonomy, link to source possession by exact period and poss_num and offense.
        raw=pd.read_parquet(loc(root,f"ncaa_mbb_pbp_{yr}.parquet"),columns=["contest_id","period","poss_num","event_type","event_result","event_team_espn_team_id","poss_team_espn_team_id","turnover_type","is_team_turnover","shot_value","is_transition"])
        raw["contest"]=raw.contest_id.astype(str);raw=raw[raw.contest.isin(ids)].copy()
        raw["team"]=pd.to_numeric(raw.poss_team_espn_team_id,errors="coerce");raw["eventteam"]=pd.to_numeric(raw.event_team_espn_team_id,errors="coerce")
        rturn=raw[raw.event_type.astype(str).str.lower().eq("turnover") & raw.team.eq(raw.eventteam)&raw.poss_num.notna()].copy()
        # Unique nonconflicting source possession turnover type. Type strings retained, not inferred.
        rturn["tt"]=rturn.turnover_type.fillna("UNKNOWN").astype(str)
        ct=rturn.groupby(["contest","period","poss_num","team"]).tt.agg(lambda v: v.iloc[0] if v.nunique()==1 else "CONFLICT").reset_index()
        p=p.merge(ct,on=["contest","period","poss_num","team"],how="left",validate="one_to_one").sort_values(["contest","period","poss_num"],kind="stable")
        p["prev_tt"]=p.groupby(["contest","period"],sort=False).tt.shift()
        # classify only explicit text for violations/offensive fouls/out-of-bounds as dead-ball proxies.
        # Steal-tagged starts are live-ball proxy, not independent event certification.
        dead=p.prev_tt.fillna("").str.lower().str.contains("out of bounds|travel|shot clock|offensive foul|three second|five second|ten second|double dribble|carrying|backcourt|violation",regex=True)
        live=p.category.eq("STEAL_TAG") & p.tag_agree
        dead=dead & p.category.eq("TURNOVER_TAG") & p.tag_agree
        p["ballclass"]=np.select([live,dead,p.category.isin(cats[:2])],["STEAL_LINK_PROXY","DEADBALL_EXPLICIT_PROXY","TURNOVER_UNRESOLVED"],default="OTHER")
        for c,z in p.groupby("ballclass"):
            links.append(dict(year=yr,ballclass=c,n=len(z),transition=avg(z.trans),ppp=avg(z.pts),shot_access=avg(z.shot),type_examples="|".join(sorted(set(z.prev_tt.dropna().astype(str)))[:30])))
        # Shot quality proxy: raw shot event attempts and makes, categorized by provider transition tag.
        r=raw.copy();r["value"]=pd.to_numeric(r.shot_value,errors="coerce");r["result"]=r.event_result.astype(str).str.lower()
        r=r[r.value.isin([1,2,3])&r.result.isin(["made","missed"])&r.eventteam.notna()&r.is_transition.notna()].copy()
        r["made"]=r.result.eq("made").astype(int);r["points"]=r.value*r.made;r["trans"]=r.is_transition.astype(int);r["team"]=r.eventteam.astype(int)
        r["type"]=r.event_type.astype(str)
        sg=r.groupby(["contest","team"],as_index=False).points.sum().merge(g[["contest","team","points"]],on=["contest","team"],suffixes=("_shot","_game"))
        sg=sg[sg.points_shot.eq(sg.points_game)];sg=sg[sg.contest.isin(sg.groupby("contest").size().loc[lambda x:x==2].index)]
        r=r.merge(sg[["contest","team"]],on=["contest","team"],validate="many_to_one")
        shotqa.append(dict(year=yr,sides=len(g),matched_sides=len(sg),attempts=len(r)))
        # Fit conversion reference by value + transition + shot type. No target-season conversion used.
        shots=r.groupby(["contest","team","value","trans","type"],as_index=False).agg(attempts=("made","size"),made=("made","sum"))
        shotmap=collections.defaultdict(list)
        for v in shots.itertuples():shotmap[(v.contest,v.team)].append((int(v.value),int(v.trans),v.type,int(v.attempts),int(v.made)))
        for (gid,t),z in p.groupby(["contest","team"],sort=False):
            v=z.iloc[0];counts=np.array([[(z.category==c).sum(),((z.category==c)&z.trans.eq(1)).sum(),z.loc[z.category==c,"pts"].sum()] for c in cats],float)
            bs=z.ballclass.value_counts().to_dict()
            data.append(dict(year=yr,contest=gid,team=int(t),opp=int(v.opp),date=v.date,home=int(v.home),espn_id=int(v.espn_game_id) if pd.notna(v.espn_game_id) else None,points=int(z.pts.sum()),n=len(z),trans=int(z.trans.sum()),half_n=int((1-z.trans).sum()),half_shot=int(z.loc[z.trans.eq(0),"shot"].sum()),half_pts=int(z.loc[z.trans.eq(0),"pts"].sum()),counts=counts,live_n=int(bs.get("STEAL_LINK_PROXY",0)),dead_n=int(bs.get("DEADBALL_EXPLICIT_PROXY",0)),shots=shotmap.get((gid,t),[])))
# Prior season shot conversion expectation, estimated only on previous date for development; later fixed.
shist=collections.defaultdict(lambda:[0.,0.])
for yr in (2025,2026,2027):
    by=collections.defaultdict(list)
    for r in data:
        if r["year"]==yr:by[r["date"]].append(r)
    for date,rs in sorted(by.items()):
        for r in rs:
            ex=act=att=0.;half_ex=half_att=0.
            for val,tr,typ,n,m in r["shots"]:
                a,b=shist[(val,tr,typ)];pr=(a+30*{1:.72,2:.50,3:.34}[val])/(b+30)
                ex+=val*n*pr;act+=val*m;att+=n
                if tr==0:half_ex+=val*n*pr;half_att+=n
            r["expected"]=ex;r["conv"]=act-ex;r["attempts"]=att;r["half_expected"]=half_ex;r["half_attempts"]=half_att
        if yr==2025 and date<="2025-01-15":
            for r in rs:
                for val,tr,typ,n,m in r["shots"]:
                    a=shist[(val,tr,typ)];a[0]+=m;a[1]+=n
# Strict prior date opponent offense/defense histories. Separate creation and denial blocks.
cases=[]
for yr in (2025,2026,2027):
    games=collections.defaultdict(list)
    for r in data:
        if r["year"]==yr:games[r["contest"]].append(r)
    days=collections.defaultdict(list)
    for z in games.values():
        if len(z)==2 and z[0]["home"]!=z[1]["home"]:days[z[0]["date"]].append(sorted(z,key=lambda r:-r["home"]))
    H=collections.defaultdict(list);D=collections.defaultdict(list)
    for day,gs in sorted(days.items()):
        for h,a in gs:
            pair=[]
            for r in (h,a):
                aa=H[r["team"]];bb=D[r["opp"]]
                if min(len(aa),len(bb))<3:break
                def features(z):
                    n=sum(v["n"] for v in z);t=sum(v["trans"] for v in z);c=np.sum([v["counts"] for v in z],axis=0);m=lambda k:avg([v[k] for v in z]);ratio=lambda k,d:(sum(v[k] for v in z)+10*.75)/(sum(v[d] for v in z)+10)
                    return [m("n"),m("points"),sum(v["points"] for v in z)/n,t/n,np.std([v["points"]/v["n"] for v in z]),np.std([v["n"] for v in z]),np.log1p(len(z)),*(c[:,0]/n),*((c[:,1]+10*.2)/(c[:,0]+10)),ratio("half_shot","half_n"),m("expected"),m("conv"),m("attempts"),m("half_expected"),m("half_attempts"),m("live_n"),m("dead_n")]
                x=features(aa);z=features(bb);base=x[:7]+z[:7]+[r["home"]]
                pair.append(dict(r,base=base,off=x[7:],de=z[7:],raw_trans=.5*(x[3]+z[3]),raw_pace=.5*(x[0]+z[0]),raw_ppp=.5*(x[2]+z[2]),own_n=len(aa),opp_n=len(bb)))
            if len(pair)==2:cases.append(dict(year=yr,contest=h["contest"],date=day,h=pair[0],a=pair[1]))
        for h,a in gs:
            for r in (h,a):H[r["team"]].append(r);D[r["opp"]].append(r)
tr=[r for r in cases if r["year"]==2025 and r["date"]<="2025-01-15"];ca=[r for r in cases if r["year"]==2025 and r["date"]>"2025-01-15"]
sides=lambda gs:[r[k] for r in gs for k in ("h","a")]
train=sides(tr);cal=sides(ca);metrics=[];coef=[];models={}
def xf(r,mode):return r["base"]+(r["off"] if mode in ("OFF","BOTH") else [])+(r["de"] if mode in ("DEF","BOTH") else [])
# targets are pregame estimates of actual observed rates (weighted by actual exposure for conditional heads)
def target(r,t):
    if t=="transition":return r["trans"]/r["n"],r["n"]
    if t=="half_access":return r["half_shot"]/max(1,r["half_n"]),r["half_n"]
    if t=="shot_expected":return r["expected"]/r["n"],r["n"]
    if t=="conversion":return r["conv"]/r["n"],r["n"]
    if t=="ppp":return r["points"]/r["n"],r["n"]
    if t.startswith("start_"):
        j=int(t[-1]);return r["counts"][j,0]/r["n"],r["n"]
    j=int(t[-1]);return r["counts"][j,1]/max(1,r["counts"][j,0]),r["counts"][j,0]
targets=["transition","half_access","shot_expected","conversion","ppp"]+[f"start_{j}" for j in range(3)]+[f"conditional_{j}" for j in range(3)]
for t in targets:
    for mode in ("BASE","OFF","DEF","BOTH"):
        rs=[r for r in train if target(r,t)[1]>0];y,w=zip(*(target(r,t) for r in rs));f=fit([xf(r,mode) for r in rs],y,w,alpha=200);models[(t,mode)]=f
        sc,est=f.steps[0][1],f.steps[1][1];coef.append(dict(target=t,mode=mode,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=est.coef_.tolist(),intercept=float(est.intercept_)))
for yr in (2026,2027):
    test=sides([r for r in cases if r["year"]==yr])
    for t in targets:
        rs=[r for r in test if target(r,t)[1]>0];y,w=map(np.array,zip(*(target(r,t) for r in rs)))
        for mode in ("BASE","OFF","DEF","BOTH"):
            p=models[t,mode].predict([xf(r,mode) for r in rs]);p=np.clip(p,0,1) if t in ("transition","half_access") or t.startswith(("start_","conditional_")) else p
            metrics.append(dict(year=yr,target=t,model=mode,n=len(rs),exposure=float(w.sum()),mae=avg(np.abs(p-y)),weighted_mae=float(np.average(np.abs(p-y),weights=w)),weighted_mse=float(np.average((p-y)**2,weights=w))))
        if t=="transition":
            p=np.array([r["raw_trans"] for r in rs]);metrics.append(dict(year=yr,target=t,model="RAW",n=len(rs),exposure=float(w.sum()),mae=avg(np.abs(p-y)),weighted_mae=float(np.average(np.abs(p-y),weights=w)),weighted_mse=float(np.average((p-y)**2,weights=w))))
# Mean score heads: simple pooled, direct PPP, decomposed opportunity+conversion; pace jointly estimated.
pace=fit([r["h"]["base"]+r["a"]["base"] for r in tr],[(r["h"]["n"]+r["a"]["n"])/2 for r in tr])
def predict(gs):
    ss=sides(gs);xx=[xf(r,"BOTH") for r in ss];p=pace.predict([r["h"]["base"]+r["a"]["base"] for r in gs]);p=np.clip(p,45,95)
    direct=models["ppp","BOTH"].predict(xx).reshape(-1,2)
    dec=(models["shot_expected","BOTH"].predict(xx)+models["conversion","BOTH"].predict(xx)).reshape(-1,2)
    base=np.array([[r[k]["raw_ppp"] for k in ("h","a")] for r in gs])
    return {"RAW":p[:,None]*base,"DIRECT":p[:,None]*direct,"DECOMP":p[:,None]*dec,"BLEND":p[:,None]*(.5*direct+.5*dec)}
def actual(gs):return np.array([[r[k]["points"] for k in ("h","a")] for r in gs])
# Objective selection: use first half of calibration dates to fit residual/uncertainty,
# second half to select candidates; fixed transfer evaluation.
cd=sorted(set(r["date"] for r in ca));cut=cd[len(cd)//2];c1=[r for r in ca if r["date"]<cut];c2=[r for r in ca if r["date"]>=cut]
c1p=predict(c1);c2p=predict(c2);c1y=actual(c1);c2y=actual(c2)
# hierarchical shrinkage of game-level score residual covariance using team past residuals
# within calibration only; conditional profile estimated on prior dates in each evaluated cohort.
# Fixed regression of log residual squared on pregame own/opp variance and sample exposure.
V={}
for m in c1p:
    e=c1y-c1p[m];global_var=np.var(e,axis=0,ddof=1)
    f=[]
    for j,k in enumerate(("h","a")):
        X=np.array([[r[k]["base"][4],r[k]["base"][11],r[k]["base"][5],r[k]["base"][12],r[k]["base"][6],r[k]["base"][13]] for r in c1])
        f.append(fit(X,np.log(e[:,j]**2+9),alpha=200))
    V[m]=(e,e.mean(axis=0),global_var,f)
# paired empirical shocks, independent vs calibrated conditional scale, 2048 common random draws.
def sim(gs,means,m,mode,seed):
    e,em,var,f=V[m];rng=np.random.default_rng(seed);n=len(gs);idx=rng.integers(0,len(e),(n,2048));out=[]
    refs=[]
    for j,k in enumerate(("h","a")):
        X=np.array([[u[k]["base"][4],u[k]["base"][11],u[k]["base"][5],u[k]["base"][12],u[k]["base"][6],u[k]["base"][13]] for u in c1])
        refs.append(np.exp(f[j].predict(X)).mean())
    for i,r in enumerate(gs):
        shock=e[idx[i]].copy()
        if mode=="INDEPENDENT":shock[:,1]=e[rng.integers(0,len(e),2048),1]
        if mode=="HIER":
            ratio=[]
            for j,k in enumerate(("h","a")):
                x=r[k]["base"];v=float(np.exp(f[j].predict([[x[4],x[11],x[5],x[12],x[6],x[13]]])[0]))
                # log-square regression biased for raw variance; normalize to mean fitted calibration log variance.
                # fixed shrink to unconditional uncertainty; use calibrated relative scale only.
                ref=refs[j]
                ratio.append(np.sqrt(np.clip(.5+.5*v/ref,.5,2)))
            shock=em+(shock-em)*np.array(ratio)
        z=np.maximum(0,np.rint(means[i]+shock));h=z[:,0];a=z[:,1];ma=h-a;to=h+a;fav=1 if means[i,0]>=means[i,1] else -1
        out.append([h.mean(),a.mean(),np.quantile(h,.1),np.quantile(a,.1),np.quantile(h,.2),np.quantile(a,.2),np.mean(h<=60),np.mean(a<=60),np.mean(ma>0)+.5*np.mean(ma==0),np.quantile(ma,.1),np.quantile(ma,.9),np.quantile(to,.1),np.quantile(to,.9),np.mean(ma*fav>=25),np.corrcoef(h,a)[0,1]])
    return np.array(out)
def grade(y,p):
    h,a=y[:,0],y[:,1];m=h-a;t=h+a;mh,ma=p[:,0],p[:,1];yy=y.ravel();q10=p[:,2:4].ravel();q20=p[:,4:6].ravel();p60=p[:,6:8].ravel()
    return dict(n=len(y),margin_mae=avg(np.abs(m-mh+ma)),total_mae=avg(np.abs(t-mh-ma)),win_acc=avg((mh>ma)==(h>a)),win_brier=avg((p[:,8]-(h>a))**2),q10_loss=float(pin(yy,q10,.1)),q20_loss=float(pin(yy,q20,.2)),q10_cover=avg(yy<=q10),p60_brier=avg((p60-(yy<=60))**2),margin80=avg((m>=p[:,9])&(m<=p[:,10])),total80=avg((t>=p[:,11])&(t<=p[:,12])),corr=avg(p[:,14]))
calstats=[];selection={};variants=[(m,s) for m in c1p for s in ("PAIRED","INDEPENDENT","HIER")]
for m,s in variants:
    p=sim(c2,c2p[m],m,s,440);calstats.append(dict(model=m+"_"+s,**grade(c2y,p)))
for obj in ("margin_mae","total_mae","q10_loss","p60_brier","win_brier"):
    selection[obj]=min(calstats,key=lambda r:r[obj])["model"]
transfer=[];ledger=[]
for yr in (2026,2027):
    gs=[r for r in cases if r["year"]==yr];y=actual(gs);pp=predict(gs)
    for m,s in variants:
        p=sim(gs,pp[m],m,s,440+yr);name=m+"_"+s;transfer.append(dict(year=yr,model=name,**grade(y,p)))
        if yr==2027:
            for r,z,v in zip(gs,y,p):
                ledger.append(dict(game_id=r["h"]["espn_id"],date=r["date"],home=r["h"]["team"],away=r["a"]["team"],actual_h=int(z[0]),actual_a=int(z[1]),model=name,mean_h=v[0],mean_a=v[1],h_q10=v[2],a_q10=v[3],h_q20=v[4],a_q20=v[5],h_p60=v[6],a_p60=v[7],p_home=v[8],m10=v[9],m90=v[10],t10=v[11],t90=v[12],p_fav25=v[13],corr=v[14]))
pd.DataFrame(ledger).to_json(O/"current_cases.jsonl",orient="records",lines=True)
result=dict(train_games=len(tr),cal1_games=len(c1),cal2_games=len(c2),cal_cutoff=cut,desc=desc,turnover_linkage=links,shotqa=shotqa,mechanism_metrics=metrics,calibration=calstats,selection=selection,transfer=transfer,coefficients=coef,limits="Source start and possession labels not independently certified. Steal and explicit dead-ball text are proxies; unresolved turnover retained. Observed shot mix is a category expectation, not tracking xFG. Conditional heads weighted by actual exposure during training/evaluation, not used as pregame input. Hierarchical relative variance is a shrinkage proxy, not Bayesian parameter identification. Historical D1/vintage unknown; previously consumed transfer dates; no production champion.")
(O/"summary.json").write_text(json.dumps(result,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
print(json.dumps({k:result[k] for k in ("train_games","cal1_games","cal2_games","selection","transfer","turnover_linkage")},default=str))
