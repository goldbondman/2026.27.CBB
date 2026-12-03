import json,hashlib,collections,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import brier_score_loss,log_loss,mean_absolute_error
O=Path("pdi2_results");O.mkdir(exist_ok=True)
def loc(root,name):
    a=list(Path(root).rglob(name));assert len(a)==1,(root,name,len(a));return a[0]
def div(a,b):return a/b if b else None
def clean(v):return str(v) if pd.notna(v) else ""
def num(v):
    try:return int(float(v)) if pd.notna(v) else None
    except:return None
def iso(v):return pd.to_datetime(v,format="mixed").strftime("%Y-%m-%d")
# Do not use source possession IDs, source possession team, transition, or source lineup in boundary inference.
# Inference from raw event team/type/result, FT trip metadata and score changes.
def reconstruct(rows,home,away):
    other={home:away,away:home};out=[];flags=collections.Counter()
    team=None;start=None;pts=0;pending=False;miss=False;lastperiod=None;prevh=preva=0;last_i=None
    def close(i,why):
        nonlocal team,start,pts,pending,miss
        if team is not None and start is not None:
            out.append((lastperiod,start,i,team,pts,why))
        team=start=None;pts=0;pending=miss=False
    def begin(t,i):
        nonlocal team,start
        if t in other:team=t;start=i
    for i,r in enumerate(rows):
        per=num(r.period);t=num(r.event_team_espn_team_id);typ=clean(r.event_type).lower();res=clean(r.event_result).lower();val=num(r.shot_value)
        h=num(r.home_score);a=num(r.away_score)
        if h is None or a is None:flags["missing_score"]+=1;continue
        dh=h-prevh;da=a-preva;prevh=h;preva=a
        if dh<0 or da<0 or (dh>0 and da>0):flags["score_revision"]+=1
        scoring=home if dh>0 else away if da>0 else None;inc=max(0,dh)+max(0,da)
        if per!=lastperiod:
            if team is not None:close(last_i,"period_end")
            lastperiod=per
        shot=val in (1,2,3) and res in ("made","missed")
        ft=shot and val==1
        reb="rebound" in typ
        dr=reb and "defensive" in typ;orr=reb and "offensive" in typ
        tov="turnover" in typ;steal="steal" in typ
        if inc and not shot:flags["non_shot_score"]+=1
        if shot:
            if t not in other:flags["unknown_shooter"]+=1;continue
            if pending and (not ft or t!=team):close(last_i,"made_fg")
            if team is not None and t!=team:close(last_i,"implicit_change");flags["implicit_change"]+=1
            if team is None:begin(t,i)
            if scoring is not None and scoring!=team:flags["score_team_conflict"]+=1
            pts+=inc
            if ft:
                n=num(r.ft_number);k=num(r.ft_attempts)
                if n is None or k is None or n>k or n<1:flags["unknown_ft_trip"]+=1;pending=False;miss=res=="missed"
                elif n==k:
                    pending=res=="made";miss=res=="missed"
                else:pending=False;miss=False
            else:pending=res=="made";miss=res=="missed"
        elif dr and t in other:
            if pending:close(last_i,"made_fg")
            if team is None:flags["unassigned_rebound"]+=1
            elif team!=t:close(i,"def_rebound")
            else:flags["rebound_team_conflict"]+=1;close(i,"rebound_conflict")
            # Do not start a phantom possession until next substantive offensive event.
        elif orr and t in other:
            if pending:close(last_i,"made_fg")
            if team is None:begin(t,i)
            elif team!=t:flags["off_rebound_conflict"]+=1;close(last_i,"implicit_change");begin(t,i)
            miss=False
        elif tov or steal:
            owner=other.get(t) if steal else t
            if owner not in other:flags["unknown_turnover_team"]+=1
            else:
                if pending:close(last_i,"made_fg")
                # A steal + turnover pair often describes same action. Deduplicate by clock/team and adjacent action.
                clock=clean(r.clock)
                if out and out[-1][0]==per and out[-1][3]==owner and out[-1][5]=="turnover" and i-out[-1][2]<=2 and clock==clean(rows[out[-1][2]].clock):
                    flags["paired_turnover_dedup"]+=1
                else:
                    if team is not None and team!=owner:close(last_i,"implicit_change");flags["implicit_change"]+=1
                    if team is None:begin(owner,i)
                    close(i,"turnover")
        elif "jumpball" in typ or "jump ball" in typ:
            flags["jumpball_uncertain"]+=1
        elif inc:
            # Keep score discrepancy visible, not repaired by the reference.
            flags["unallocated_points"]+=inc
        last_i=i
    if team is not None:close(last_i,"period_end")
    return out,flags

# Synthetic fixtures exercise shot/rebound/turnover/and-one without provider possession labels.
from types import SimpleNamespace as N
def e(t,typ,res="",v=None,h=0,a=0,n=None,k=None,clock="10:00",period=1):
    return N(period=period,event_team_espn_team_id=t,event_type=typ,event_result=res,shot_value=v,home_score=h,away_score=a,ft_number=n,ft_attempts=k,clock=clock)
fixtures=[
([e(1,"Layup","made",2,2),e(2,"Layup","missed",2,2),e(1,"Defensive Rebound",h=2),e(1,"Turnover",h=2)],[(1,2),(2,0),(1,0)]),
([e(1,"Layup","made",2,2),e(1,"Free Throw","made",1,3,n=1,k=1),e(2,"Turnover",h=3)],[(1,3),(2,0)]),
([e(1,"Layup","missed",2),e(1,"Offensive Rebound"),e(1,"Layup","made",2,2),e(2,"Turnover",h=2),e(1,"Steal",h=2)],[(1,2),(2,0)])]
for events,expected in fixtures:
    got,fl=reconstruct(events,1,2);assert [(x[3],x[4]) for x in got]==expected,(got,expected)
qa=[];boundary=[];types=collections.Counter();transitionstats=[];seqstats=[];lineupqa=[];profiles=[];cases=[];simcases=[];gamefeatures=[];match_rows=[]
# Source validated game sides from PDI1; all chronological modeling uses source-defined possessions,
# separate from experimental independent parser. No claim that source boundary is ground truth.
for root,years in (("historical",(2025,2026)),("current",(2027,))):
    summary=json.loads(loc(root,"summary.json").read_text())
    for x in summary["manifest"]:
        assert hashlib.file_digest(loc(root,f"ncaa_mbb_{x['kind']}_{x['season']}.parquet").open("rb"),"sha256").hexdigest()==x["sha256"]
    gt=pd.read_csv(loc(root,"team_game.csv"),dtype={"contest":str})
    gt["date"]=pd.to_datetime(gt.date,format="mixed").dt.strftime("%Y-%m-%d")
    for yr in years:
        g=gt[gt.year==yr].copy();ids=set(g.contest)
        if yr==2027:assert g.date.max()<="2026-12-02"
        pp=["contest_id","period","poss_num","poss_team_espn_team_id","pts","last_event_type","first_shot_type","is_transition","start_event_type","home_espn_team_id","away_espn_team_id","espn_game_id"]+[f"{side}_{i}_player_id" for side in ("home","away") for i in range(1,6)]
        p=pd.read_parquet(loc(root,f"ncaa_mbb_possessions_{yr}.parquet"),columns=pp);p=p[p.contest_id.astype(str).isin(ids)].copy()
        p["contest"]=p.contest_id.astype(str);p["team"]=pd.to_numeric(p.poss_team_espn_team_id,errors="coerce").astype(int)
        p["homeid"]=pd.to_numeric(p.home_espn_team_id,errors="coerce").astype(int);p["awayid"]=pd.to_numeric(p.away_espn_team_id,errors="coerce").astype(int)
        p=p.merge(g[["contest","team","opp","date","points","home","espn_game_id"]].rename(columns={"espn_game_id":"espn_id"}),on=["contest","team"],validate="many_to_one")
        p=p.sort_values(["contest","team","period","poss_num"],kind="stable")
        p["empty"]=(p.pts==0).astype(int);p["turn"]=(p.last_event_type.isin(["Turnover","Steal"])).astype(int)
        p["trans"]=p.is_transition.astype(int);p["no_shot"]=p.first_shot_type.isna().astype(int)
        p["prev_empty"]=p.groupby(["contest","team","period"],sort=False)["empty"].shift()
        p["prev_turn"]=p.groupby(["contest","team","period"],sort=False).turn.shift()
        p["prev_pts"]=p.groupby(["contest","team","period"],sort=False).pts.shift()
        p["post_opp_turn"]=p.start_event_type.isin(["Turnover","Steal"]).astype(int)
        p["run"]=p.groupby(["contest","team","period"],sort=False)["empty"].transform(lambda x:x.groupby(x.eq(0).cumsum()).cumsum())
        p["prev_run"]=p.groupby(["contest","team","period"],sort=False).run.shift()
        p["escalate"]=((p.prev_run==1)&(p.run==2)).astype(int)
        # First failure: first empty own offensive possession, distinct from game-first failure.
        # Classification limited to source last-event and no-shot indicator.
        first=p[p["empty"].eq(1)].groupby(["contest","team"],sort=False).head(1).copy()
        first["first_turn"]=first.turn;first["first_noshot"]=first.no_shot
        first["first_type"]=np.where(first.turn.eq(1),"turnover",np.where(first.no_shot.eq(1),"no_shot","shot_or_other"))
        for kind,n in first.first_type.value_counts().items():types[(yr,"FIRST_EMPTY",kind)]+=int(n)
        for tr in (0,1):
            z=p[p.trans.eq(tr)];transitionstats.append(dict(year=yr,transition=tr,n=len(z),ppp=float(z.pts.mean()),empty=float(z["empty"].mean()),turn=float(z.turn.mean())))
        for prev in (0,1,2,3,4,5):
            z=p[p.prev_run.eq(prev)];seqstats.append(dict(year=yr,previous_empty_run=prev,n=len(z),p_empty=float(z["empty"].mean())))
        # Lineups: only nonmissing, five distinct players per team, disjoint sets.
        def lineup(row,side):
            a=[clean(getattr(row,f"{side}_{i}_player_id")) for i in range(1,6)]
            return tuple(sorted(a)) if all(a) and len(set(a))==5 else ()
        # Build lineups from raw columns as strings, no inferred substitutions.
        homecols=[f"home_{i}_player_id" for i in range(1,6)];awaycols=[f"away_{i}_player_id" for i in range(1,6)]
        hl=p[homecols].fillna("").astype(str).to_numpy();al=p[awaycols].fillna("").astype(str).to_numpy()
        lv=[];off=[];de=[]
        homeflags=p.home.to_numpy()
        for i,(h,a) in enumerate(zip(hl,al)):
            hh=tuple(sorted(h));aa=tuple(sorted(a));valid=all(hh) and all(aa) and len(set(hh))==len(set(aa))==5 and not set(hh)&set(aa)
            lv.append(bool(valid));off.append("|".join(hh if homeflags[i] else aa) if valid else "");de.append("|".join(aa if homeflags[i] else hh) if valid else "")
        p["lineup_valid"]=lv;p["off_lu"]=off;p["def_lu"]=de
        lineupqa.append(dict(year=yr,possessions=len(p),valid_five_each=int(sum(lv)),games=int(p[p.lineup_valid].contest.nunique())))
        # Independently reconstruct a fixed deterministic sample of games, stratified by season/date.
        # The parser NEVER sees provider possession IDs/team. Evaluation uses provider groups only afterward.
        sample=sorted(ids,key=lambda v:hashlib.sha256((str(yr)+":"+v).encode()).hexdigest())[:300]
        cc=["contest_id","period","clock","event_team_espn_team_id","event_type","event_result","shot_value","home_score","away_score","ft_number","ft_attempts","poss_num","poss_team_espn_team_id"]
        raw=pd.read_parquet(loc(root,f"ncaa_mbb_pbp_{yr}.parquet"),columns=cc);raw=raw[raw.contest_id.astype(str).isin(sample)]
        bq=collections.Counter();fcount=collections.Counter();bdetails=[]
        for gid,rg in raw.groupby("contest_id",sort=False):
            gid=str(gid);gg=g[g.contest.eq(gid)];home=int(gg[gg.home.eq(1)].team.iloc[0]);away=int(gg[gg.home.eq(0)].team.iloc[0])
            ev=list(rg.itertuples(index=False));rec,fl=reconstruct(ev,home,away);fcount.update(fl)
            actual={int(r.team):int(r.points) for r in gg.itertuples()};rp={t:sum(x[4] for x in rec if x[3]==t) for t in actual}
            # Compare the ordered team/points sequence with the source possession archive, using
            # edit distance alignment (not mere equality of total score).
            ref=p[p.contest.eq(gid)].sort_values(["period","poss_num"],kind="stable")
            rr=[(int(x.period),int(x.team),int(x.pts)) for x in ref.itertuples()];aa=[(int(x[0]),int(x[3]),int(x[4])) for x in rec]
            prev=list(range(len(rr)+1))
            for i,v in enumerate(aa,1):
                now=[i]
                for j,w in enumerate(rr,1):now.append(min(now[-1]+1,prev[j]+1,prev[j-1]+(v!=w)))
                prev=now
            ed=prev[-1];bq["games"]+=1;bq["score_exact"]+=int(rp==actual);bq["count_exact"]+=int(len(rr)==len(aa));bq["sequence_exact"]+=int(rr==aa);bq["source_poss"]+=len(rr);bq["independent_poss"]+=len(aa);bq["edit_distance"]+=ed
            bdetails.append(dict(year=yr,contest=gid,source_poss=len(rr),independent_poss=len(aa),edit_distance=ed,score_exact=rp==actual,flags=dict(fl)))
        qa.append(dict(year=yr,**dict(bq),flags=dict(fcount)));boundary+=bdetails
        # Aggregate actual outcomes and mechanism counts; use prior date only for predictive inputs.
        daily=[]
        firstmap={(v.contest,v.team):int(v.first_turn) for v in first.itertuples()}
        for (gid,t),z in p.groupby(["contest","team"],sort=False):
            v=z.iloc[0];ft=firstmap.get((gid,t))
            # Opportunity proxy following opponent turnover: observed next possession shot access and points.
            # Not true shot quality, and source start type may refer to previous event.
            after=z[z.post_opp_turn.eq(1)]
            after_empty=z[z.prev_run.eq(1)];drought=z[z.prev_run.ge(2)]
            trans=z[z.trans.eq(1)];half=z[z.trans.eq(0)]
            def bins(x):return np.bincount(np.minimum(x.pts.astype(int),4),minlength=5).tolist()
            def trcounts(x):
                return [[int(((x.prev_empty==a)&(x["empty"]==b)).sum()) for b in (0,1)] for a in (0,1)]
            row=dict(year=yr,contest=gid,team=int(t),opp=int(v.opp),date=v.date,home=int(v.home),espn_id=num(v.espn_id),points=int(z.pts.sum()),poss=len(z),empty=float(z["empty"].mean()),turn=float(z.turn.mean()),trans_n=len(trans),trans_pts=int(trans.pts.sum()),half_n=len(half),half_pts=int(half.pts.sum()),first_turn=ft,escalate_n=len(after_empty),escalate_y=int(after_empty["empty"].sum()),recover_n=len(drought),recover_y=int((1-drought["empty"]).sum()),after_n=len(after),after_shot=int((1-after.no_shot).sum()),after_pts=int(after.pts.sum()),maxrun=int(z.run.max()),bins=bins(z),markov=trcounts(z),trans_bins=bins(trans),half_bins=bins(half))
            daily.append(row)
        # Lineup history / exact unit pairing, use game-date block. Report prediction only on already observed units.
        # Actual future lineup identity is NOT pregame available, so this is conditional lineup research.
        offhist=collections.defaultdict(lambda:[0,0]);defhist=collections.defaultdict(lambda:[0,0]);teamoh=collections.defaultdict(lambda:[0,0]);teamdh=collections.defaultdict(lambda:[0,0])
        lu_stats=collections.defaultdict(lambda:[0,0.,0.,0.])
        for date,z in p[p.lineup_valid].groupby("date",sort=True):
            agg=z.groupby(["team","opp","off_lu","def_lu"],sort=False).pts.agg(["size","sum"]).reset_index()
            for v in agg.itertuples():
                a=offhist[(v.team,v.off_lu)];b=defhist[(v.opp,v.def_lu)];c=teamoh[v.team];d=teamdh[v.opp]
                if min(c[0],d[0])<50:continue
                base=(c[1]/c[0]+d[1]/d[0])/2
                if min(a[0],b[0])<20:continue
                lp=(a[1]+50*c[1]/c[0])/(a[0]+50);dp=(b[1]+50*d[1]/d[0])/(b[0]+50);pred=(lp+dp)/2
                # absolute error on realized same-lineup matchup group mean, weighted possessions.
                x=lu_stats["MATURE"];x[0]+=v.size;x[1]+=v.size*abs(v.sum/v.size-base);x[2]+=v.size*abs(v.sum/v.size-pred);x[3]+=1
            for v in agg.itertuples():
                for k,h in [((v.team,v.off_lu),offhist),((v.opp,v.def_lu),defhist),(v.team,teamoh),(v.opp,teamdh)]:
                    h[k][0]+=v.size;h[k][1]+=v.sum
        lineupqa[-1]["conditional_mature_n"]=lu_stats["MATURE"][0];lineupqa[-1]["control_mae"]=div(lu_stats["MATURE"][1],lu_stats["MATURE"][0]);lineupqa[-1]["lineup_mae"]=div(lu_stats["MATURE"][2],lu_stats["MATURE"][0])
        H=collections.defaultdict(list);D=collections.defaultdict(list)
        for date,dr in pd.DataFrame(daily).groupby("date",sort=True):
            rows=dr.to_dict("records")
            for r in rows:
                a=H[r["team"]];b=D[r["opp"]]
                if min(len(a),len(b))<3:continue
                m=lambda z,k:float(np.mean([x[k] for x in z]))
                rat=lambda z,y,n,prior:(sum(x[y] for x in z)+20*prior)/(sum(x[n] for x in z)+20)
                base=[m(a,"points"),m(b,"points"),m(a,"poss"),m(b,"poss"),r["home"]]
                feats=[m(a,"empty"),m(b,"empty"),m(a,"turn"),m(b,"turn"),m(a,"maxrun"),m(b,"maxrun"),rat(a,"escalate_y","escalate_n",.5),rat(b,"escalate_y","escalate_n",.5),rat(a,"recover_y","recover_n",.48),rat(b,"recover_y","recover_n",.48),rat(a,"trans_pts","trans_n",1.1),rat(b,"trans_pts","trans_n",1.1),rat(a,"half_pts","half_n",1.),rat(b,"half_pts","half_n",1.),rat(a,"after_shot","after_n",.8),rat(b,"after_shot","after_n",.8)]
                # Fixed independent categorical score distribution vs Markov dependence.
                # Pool offense and defense, shrink with 30 pseudo possessions; no realized target pace.
                prior=np.array([.5,.07,.29,.13,.01])*30
                bins=np.sum([x["bins"] for x in a+b],axis=0)+prior
                probs=bins/bins.sum();mk=np.sum([x["markov"] for x in a+b],axis=0)+np.array([[15,15],[15,15]])
                pempty=mk[:,1]/mk.sum(axis=1)
                nposs=max(40,min(100,int(round((m(a,"poss")+m(b,"poss"))/2))))
                # Exact discrete convolution / Markov dynamic program, reset at halftime.
                # 4+ bin top-coded to 4: rare, disclosed.
                iid=np.array([1.])
                for _ in range(nposs):iid=np.convolve(iid,probs)
                positive=probs[1:]/sum(probs[1:]);state=np.zeros((2,4*nposs+1));state[0,0]=1.
                for j in range(nposs):
                    if j in (0,nposs//2):
                        mass=state.sum(axis=0);state=np.array([mass,np.zeros_like(mass)])
                        pe=np.array([probs[0],probs[0]])
                    else:pe=pempty
                    nxt=np.zeros_like(state)
                    for st in (0,1):
                        nxt[1]+=state[st]*pe[st]
                        for k in range(1,5):nxt[0,k:]+=state[st,:-k]*(1-pe[st])*positive[k-1]
                    state=nxt
                mark=state.sum(axis=0)
                # Score-reference empirical residual baseline fixed in development, calibrated separately below.
                def summary_dist(v):
                    c=np.cumsum(v);return [int(np.searchsorted(c,.1)),int(np.searchsorted(c,.2)),float(np.sum(v[:61])),float(np.dot(np.arange(len(v)),v))]
                rec=dict(r,base=base,features=feats,n=len(a),opp_n=len(b),iid=summary_dist(iid),markov_dist=summary_dist(mark),ref=(m(a,"points")+m(b,"points"))/2,drought=int(r["maxrun"]>=5))
                cases.append(rec)
            for r in rows:H[r["team"]].append(r);D[r["opp"]].append(r)
        if yr==2027:
            for t,a in H.items():
                b=D[t];profiles.append(dict(team=t,n=len(a),empty_off=np.mean([x["empty"] for x in a]),empty_forced=np.mean([x["empty"] for x in b]),drought_rate=np.mean([x["maxrun"]>=5 for x in a]),drought_forced=np.mean([x["maxrun"]>=5 for x in b]),recovery=(sum(x["recover_y"] for x in a)+20*.48)/(sum(x["recover_n"] for x in a)+20),recovery_allowed=(sum(x["recover_y"] for x in b)+20*.48)/(sum(x["recover_n"] for x in b)+20)))
# Fit 2024-25 only, evaluate later seasons. Weighted event likelihood for conditional transitions.
metrics=[];coeff=[];train=[r for r in cases if r["year"]==2025]
for yr in (2026,2027):
    test=[r for r in cases if r["year"]==yr]
    for target in ("first_turn","escalation","recovery","after_turn_shot","drought"):
        for model in ("CONTROL","PDI"):
            def expand(rs):
                out=[]
                for r in rs:
                    if target in ("first_turn","drought"):
                        if r[target] is not None:out.append((r,r[target],1))
                    else:
                        n,y={"escalation":("escalate_n","escalate_y"),"recovery":("recover_n","recover_y"),"after_turn_shot":("after_n","after_shot")}[target]
                        if r[y]>0:out.append((r,1,r[y]))
                        if r[n]>r[y]:out.append((r,0,r[n]-r[y]))
                return out
            tr=expand(train);te=expand(test);xf=lambda r:r["base"]+(r["features"] if model=="PDI" else [])
            X=[xf(r) for r,y,w in tr];Y=[y for r,y,w in tr];W=[w for r,y,w in tr];Xt=[xf(r) for r,y,w in te];Yt=[y for r,y,w in te];Wt=[w for r,y,w in te]
            f=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500));f.fit(X,Y,logisticregression__sample_weight=W);pred=f.predict_proba(Xt)[:,1]
            metrics.append(dict(year=yr,target=target,model=model,train_trials=sum(W),test_trials=sum(Wt),rate=float(np.average(Yt,weights=Wt)),brier=float(brier_score_loss(Yt,pred,sample_weight=Wt)),logloss=float(log_loss(Yt,pred,sample_weight=Wt,labels=[0,1]))))
            if yr==2026:
                sc,est=f.steps[0][1],f.steps[1][1];coeff.append(dict(target=target,model=model,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=est.coef_[0].tolist(),intercept=float(est.intercept_[0])))
    # Scoring pathway transition and half-court points forecast, per-possession point outcome weighted by counts.
    # Train ridge on prior exposure-specific scoring rates, evaluate actual per-possession PPP weighted by actual path count.
    for path in ("trans","half"):
        tr=[r for r in train if r[path+"_n"]>0];te=[r for r in test if r[path+"_n"]>0]
        for model in ("CONTROL","PDI"):
            xf=lambda r:r["base"]+(r["features"] if model=="PDI" else [])
            f=make_pipeline(StandardScaler(),Ridge(alpha=50));f.fit([xf(r) for r in tr],[r[path+"_pts"]/r[path+"_n"] for r in tr],ridge__sample_weight=[r[path+"_n"] for r in tr])
            pred=f.predict([xf(r) for r in te]);mae=np.average(np.abs(pred-np.array([r[path+"_pts"]/r[path+"_n"] for r in te])),weights=[r[path+"_n"] for r in te])
            metrics.append(dict(year=yr,target=path+"_ppp",model=model,train_trials=sum(r[path+"_n"] for r in tr),test_trials=sum(r[path+"_n"] for r in te),mae=float(mae)))
    # Historical empirical scoring residual benchmark (fixed 2024-25).
    residual=np.array([r["points"]-r["ref"] for r in train])
    for model in ("EMPIRICAL","IID","MARKOV"):
        a=[]
        for r in test:
            if model=="EMPIRICAL":q10=r["ref"]+np.quantile(residual,.1);q20=r["ref"]+np.quantile(residual,.2);p60=np.mean(residual<=60-r["ref"]);mu=r["ref"]+residual.mean()
            else:q10,q20,p60,mu=r["iid" if model=="IID" else "markov_dist"]
            y=r["points"];a.append([float((y-q10)*(.1-int(y<q10))),float((y-q20)*(.2-int(y<q20))),int(y<=q10),int(y<=q20),(p60-int(y<=60))**2,abs(y-mu)])
            if yr==2027:simcases.append(dict(game_id=r["espn_id"],team=r["team"],opp=r["opp"],date=r["date"],actual=y,model=model,q10=float(q10),q20=float(q20),p60=float(p60),mean=float(mu)))
        m=np.mean(a,axis=0);metrics.append(dict(year=yr,target="score_distribution",model=model,test_trials=len(a),q10_pinball=m[0],q20_pinball=m[1],q10_cover=m[2],q20_cover=m[3],brier60=m[4],mae=m[5]))
    # Save source-defined current-game features with history for exact champion and challenger matching later.
    if yr==2027:match_rows=[{k:r[k] for k in ("espn_id","team","opp","date","points","base","features","n","opp_n","first_turn","drought","escalate_n","escalate_y","recover_n","recover_y")} for r in test]
for name,rs in [("boundary_cases",boundary),("current_profiles",profiles),("current_simulation",simcases),("current_features",match_rows)]:pd.DataFrame(rs).to_json(O/(name+".jsonl"),orient="records",lines=True)
result=dict(fixtures=len(fixtures),boundary_qa=qa,first_failure=[dict(year=y,type=t,n=n) for (y,k,t),n in types.items()],transition=transitionstats,sequence=seqstats,lineup=lineupqa,metrics=metrics,coefficients=coeff,profiles=len(profiles),eligible={str(y):sum(r["year"]==y for r in cases) for y in (2025,2026,2027)},limits="Historical D1 and source vintages not certified; source-defined possession labels used for modeling; independent parser sample is diagnostic; lineup prediction conditional on observed unit, not pregame lineup forecast; score simulator uses fixed estimated pace, top-codes 4+, no joint opponent/pace uncertainty; no exact champion or prospective certification.")
(O/"summary.json").write_text(json.dumps(result,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
print(json.dumps({k:result[k] for k in ("boundary_qa","lineup","metrics","eligible")},default=str))
