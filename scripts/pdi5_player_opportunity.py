import json,hashlib,collections,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path("pdi5_results");O.mkdir(exist_ok=True)
def loc(root,name):
    a=list(Path(root).rglob(name));assert len(a)==1,(root,name,len(a));return a[0]
def fit(X,y,w=None,alpha=100):
    f=make_pipeline(StandardScaler(),Ridge(alpha=alpha));f.fit(X,y,**({"ridge__sample_weight":w} if w is not None else {}));return f
def num(x):
    if pd.isna(x):return ""
    return str(x).removesuffix(".0")
def avg(a):return float(np.mean(a))
def div(a,b):return a/b if b else 0.
def ci(dates,d):
    x=pd.DataFrame({"d":dates,"v":d}).groupby("d").v.agg(["sum","count"]).to_numpy();rng=np.random.default_rng(51);b=x[rng.integers(0,len(x),(1000,len(x)))].sum(axis=1);return np.quantile(b[:,0]/b[:,1],[.025,.975]).tolist()
# compact provider turnover types, deliberately keep offensive/other/unknown ambiguous.
dead={"10sec","3sec","5sec","laneviolation","travel","outofbounds","shotclock","double dribble","double dribble violation","backcourt","offensivegoaltending"}
taxonomy=[];qa=[];profiles=[];games=[];playergames=[];linecases=[];absence=[];player_eval=[];teamcases=[]
for root,years in (("historical",(2025,2026)),("current",(2027,))):
    s=json.loads(loc(root,"summary.json").read_text())
    for x in s["manifest"]:assert hashlib.file_digest(loc(root,f"ncaa_mbb_{x['kind']}_{x['season']}.parquet").open("rb"),"sha256").hexdigest()==x["sha256"]
    gt=pd.read_csv(loc(root,"team_game.csv"),dtype={"contest":str});gt["date"]=pd.to_datetime(gt.date,format="mixed").dt.strftime("%Y-%m-%d")
    for yr in years:
        g=gt[gt.year.eq(yr)].copy();ids=set(g.contest);assert yr!=2027 or g.date.max()<="2026-12-02"
        lc=[f"{side}_{i}_player_id" for side in ("home","away") for i in range(1,6)]
        cols=["contest_id","period","poss_num","poss_team_espn_team_id","pts","is_transition","start_event_type","last_event_type","first_shot_type","is_assisted"]+lc
        p=pd.read_parquet(loc(root,f"ncaa_mbb_possessions_{yr}.parquet"),columns=cols)
        p["contest"]=p.contest_id.astype(str);p=p[p.contest.isin(ids)].copy();p["team"]=pd.to_numeric(p.poss_team_espn_team_id).astype(int)
        p=p.merge(g[["contest","team","opp","date","home","points","espn_game_id"]],on=["contest","team"],validate="many_to_one").sort_values(["contest","period","poss_num"],kind="stable")
        p["tr"]=p.is_transition.astype(int);p["shot"]=p.first_shot_type.notna().astype(int)
        # structural lineup only; do not impute missing or inconsistent lineups
        h=p[lc[:5]].fillna("").astype(str).to_numpy();a=p[lc[5:]].fillna("").astype(str).to_numpy();home=p.home.to_numpy()
        off=[];de=[];valid=[]
        for i,(hh,aa) in enumerate(zip(h,a)):
            hh=tuple(sorted(num(v) for v in hh));aa=tuple(sorted(num(v) for v in aa))
            good=all(hh) and all(aa) and len(set(hh))==len(set(aa))==5 and not set(hh)&set(aa)
            valid.append(bool(good));off.append(hh if good and home[i] else aa if good else ());de.append(aa if good and home[i] else hh if good else ())
        p["off"]=off;p["de"]=de;p["valid"]=valid
        # exact event identity, possession owner, lineup membership and event type
        rawcols=["contest_id","period","poss_num","event_team_espn_team_id","poss_team_espn_team_id","event_type","event_result","shot_value","player_1_id","player_2_id","player_1_clean_name","player_2_clean_name","turnover_type","is_transition","event_description"]
        raw=pd.read_parquet(loc(root,f"ncaa_mbb_pbp_{yr}.parquet"),columns=rawcols)
        raw["contest"]=raw.contest_id.astype(str);raw=raw[raw.contest.isin(ids)&raw.poss_num.notna()].copy()
        raw["owner"]=pd.to_numeric(raw.poss_team_espn_team_id,errors="coerce");raw["et"]=pd.to_numeric(raw.event_team_espn_team_id,errors="coerce");raw["pid"]=raw.player_1_id.map(num);raw["p2"]=raw.player_2_id.map(num);raw["typ"]=raw.event_type.fillna("").str.lower();raw["res"]=raw.event_result.fillna("").str.lower()
        raw["val"]=pd.to_numeric(raw.shot_value,errors="coerce")
        # use exact source possession number; all scoring attribution based on explicit event records.
        r=raw[raw.typ.isin(["steal","defensive rebound","assist","turnover","block"])| (raw.val.isin([1,2,3])&raw.res.isin(["made","missed"]))].copy()
        rm=collections.defaultdict(list)
        for v in r.itertuples():rm[(v.contest,v.period,v.poss_num)].append((v.owner,v.et,v.typ,v.res,v.val,v.pid,v.p2,num(v.player_1_clean_name),num(v.player_2_clean_name),str(v.turnover_type).lower(),str(v.event_description)))
        stats=collections.defaultdict(lambda:np.zeros(13));names=collections.Counter();types=collections.defaultdict(lambda:np.zeros(4));cov=collections.Counter();gameagg=collections.defaultdict(lambda:np.zeros(10))
        units=collections.defaultdict(lambda:np.zeros(4));previous={}
        # stats index: off_n, off_tr, def_n, def_tr_allowed, steals_link, dreb_link,
        # nontrans_assist, nontrans_attempt, nontrans_made, nontrans_points, trans_attempt,
        # trans_points, blocks. Assist attribution ONLY explicit Assist event player1.
        for v in p.itertuples():
            gid=v.contest;t=int(v.team);o=int(v.opp);key=(gid,int(v.period));pr=previous.get(key);events=rm.get((gid,v.period,v.poss_num),[])
            ga=gameagg[(gid,t)];ga[0]+=1;ga[1]+=v.tr;ga[2]+=v.pts;ga[3]+=(1-v.tr)*v.shot;ga[4]+=(1-v.tr);ga[5]+=int(v.valid)
            if v.valid:
                for pid in v.off:stats[(gid,t,pid)][0:2]+=[1,v.tr]
                for pid in v.de:stats[(gid,o,pid)][2:4]+=[1,v.tr]
                u=units[(gid,t,v.off,o,v.de)];u+=[1,v.tr,v.pts,(1-v.tr)*v.shot]
            # classify exact preceding opposite end and consistent explicit linked raw taxonomy
            if v.start_event_type in ("Steal","Turnover","Defensive Rebound"):
                if pr and pr[0]==o and pr[1]==v.start_event_type:
                    ev=pr[2];turntypes={e[9] for e in ev if e[2]=="turnover" and e[0]==o and e[1]==o}
                    steal=[e for e in ev if e[2]=="steal" and e[1]==t and e[5] and e[5] in pr[4] and v.valid and e[5] in v.off]
                    reb=[e for e in ev if e[2]=="defensive rebound" and e[1]==t and e[5] and e[5] in pr[4] and v.valid and e[5] in v.off]
                    if v.start_event_type in ("Steal","Turnover"):
                        dt=bool(turntypes) and turntypes<=dead
                        st=v.start_event_type=="Steal"
                        label="CONFLICT" if st and dt else "LINKED_STEAL" if st else "EXPLICIT_DEAD" if dt else "UNRESOLVED"
                        for typ in sorted(turntypes) or ["MISSING"]:types[(label,typ)]+=[1,v.tr,v.pts,v.shot]
                    if v.start_event_type=="Steal" or v.start_event_type=="Defensive Rebound":
                        es=steal if v.start_event_type=="Steal" else reb
                        ids2={e[5] for e in es}
                        cov["creator_link_trials"]+=1
                        if len(ids2)==1:
                            pid=next(iter(ids2));e=es[0];stats[(gid,t,pid)][4 if v.start_event_type=="Steal" else 5]+=v.tr;cov["creator_link_unique"]+=1
                            ga[6]+=v.tr;names[(t,pid,e[7])]+=1
                else:cov["start_link_mismatch"]+=1
            if v.valid:
                seen=set()
                for e in events:
                    owner,et,typ,res,val,pid,p2,nm,nm2,tt,desc=e
                    if owner!=t or not pid:continue
                    if typ=="block" and et==o and pid in v.de:
                        z=(typ,pid,desc)
                        if z not in seen:stats[(gid,o,pid)][12]+=1;seen.add(z)
                    if et!=t or pid not in v.off:continue
                    names[(t,pid,nm)]+=1
                    if typ=="assist" and v.tr==0:
                        z=(typ,pid,desc)
                        if z not in seen:stats[(gid,t,pid)][6]+=1;seen.add(z);ga[7]+=1
                    if val in (1,2,3) and res in ("made","missed"):
                        # no arbitrary same-clock dedup for shots; source score reconciled at team level
                        if v.tr:stats[(gid,t,pid)][10]+=1;stats[(gid,t,pid)][11]+=val*(res=="made")
                        else:stats[(gid,t,pid)][7]+=1;stats[(gid,t,pid)][8]+=(res=="made");stats[(gid,t,pid)][9]+=val*(res=="made");ga[8]+=1;ga[9]+=val*(res=="made")
            previous[key]=(t,v.last_event_type,events,v.off,v.de)
        for (cl,tt),z in types.items():taxonomy.append(dict(year=yr,classification=cl,raw_type=tt,n=int(z[0]),transition=int(z[1]),points=int(z[2]),shot=int(z[3])))
        qa.append(dict(year=yr,possessions=len(p),valid_lineups=int(p.valid.sum()),**dict(cov),player_game_rows=len(stats),units=len(units)))
        # source player names descriptive only, identity key team+provider player ID+season
        nmmap={}
        for (t,pid,nm),n in names.most_common():
            if nm and (t,pid) not in nmmap:nmmap[(t,pid)]=nm
        # date block, historical team residual shrink and expected rotation proxies.
        gameinfo={(r.contest,int(r.team)):r for r in g.itertuples()};days=collections.defaultdict(list)
        for gid,t in gameagg:days[gameinfo[(gid,t)].date].append((gid,t))
        bygame=collections.defaultdict(dict);unitgame=collections.defaultdict(list)
        for (gid,t,pid),z in stats.items():bygame[(gid,t)][pid]=z
        for (gid,t,ol,o,dl),z in units.items():unitgame[(gid,t)].append((ol,o,dl,z))
        th=collections.defaultdict(list);dh=collections.defaultdict(list);ph=collections.defaultdict(lambda:np.zeros(13));resid=collections.defaultdict(lambda:np.zeros(4));recent=collections.defaultdict(list)
        # player history residuals against pregame team-level rates (no opponent assignments)
        for date,keys in sorted(days.items()):
            updates=[]
            for gid,t in keys:
                r=gameinfo[(gid,t)];o=int(r.opp);z=gameagg[(gid,t)];ps=bygame[(gid,t)];own=th[t];opp=dh[o];prior=recent[t][-5:]
                if min(len(own),len(opp))>=3 and len(prior)>=3:
                    ow=np.sum(own,axis=0);op=np.sum(opp,axis=0);pool=.5*(ow[1]/ow[0]+op[1]/op[0]);half=.5*(ow[3]/ow[4]+op[3]/op[4])
                    # expected participation from past observed exposure, never target lineup.
                    w=collections.Counter()
                    for d in prior:
                        for pid,a in d.items():w[pid]+=a[0]+a[2]
                    tot=sum(w.values())
                    if tot:
                        ww={pid:n/tot for pid,n in w.items()};available=[pid for pid in ww if ww[pid]>.05 and (ph[(t,pid)][0]+ph[(t,pid)][2])>=50]
                        def feat(team,pids):
                            out=[]
                            for pid,wt in pids.items():
                                a=ph[(team,pid)];b=resid[(team,pid)];out.append((wt,np.array([a[4]/(a[0]+50),a[5]/(a[0]+50),a[6]/(a[0]+50),a[7]/(a[0]+50),a[9]/(a[7]+20),a[10]/(a[0]+50),a[11]/(a[10]+20),a[12]/(a[2]+50),b[0]/(b[1]+100),b[2]/(b[3]+100)])))
                            return np.sum([wt*a for wt,a in out],axis=0) if out else np.zeros(10)
                        owf=feat(t,ww);owfin=sum(ww[pid]*ph[(t,pid)][9]/(ph[(t,pid)][7]+20) for pid in ww)
                        w2=collections.Counter()
                        for d in recent[o][-5:]:
                            for pid,a in d.items():w2[pid]+=a[0]+a[2]
                        tw=sum(w2.values());dw={pid:n/tw for pid,n in w2.items()} if tw else {}
                        defvec=feat(o,dw)
                        base=[ow[1]/ow[0],op[1]/op[0],ow[3]/ow[4],op[3]/op[4],ow[2]/ow[0],op[2]/op[0],np.mean([a[0] for a in own]),np.mean([a[0] for a in opp]),r.home,len(own),len(opp)]
                        ft=np.r_[owf,defvec,owf[0]*owf[5],owf[2]*owfin,owf[2]*owf[4]]
                        teamcases.append(dict(year=yr,game_id=int(r.espn_game_id) if pd.notna(r.espn_game_id) else None,contest=gid,date=date,team=t,opp=o,home=int(r.home),actual=int(r.points),n=int(z[0]),transition=z[1]/z[0],half_access=div(z[3],z[4]),ppp=z[2]/z[0],base=base,player=ft.tolist(),coverage=div(z[5],z[0])))
                        # Conditional absence proxy: high past exposure, zero target observed exposure.
                        # Test redistribution ONLY among players actually observed in target valid lineups.
                        absent=[pid for pid in available if pid not in ps or ps[pid][0]+ps[pid][2]==0]
                        if z[5]/z[0]>=.95 and absent and sum(ww[pid] for pid in absent)>=.10:
                            surv=[pid for pid in ww if pid in ps and ps[pid][0]>0]
                            if len(surv)>=3:
                                target=sum(ps[pid][7] for pid in surv)
                                if target>0:
                                    # baseline past shot shares vs exposure-adjusted shot opportunity rates.
                                    prev=np.array([ph[(t,pid)][7]+1 for pid in surv]);expo=np.array([ww[pid] for pid in surv]);rates=np.array([(ph[(t,pid)][7]+5*.2)/(ph[(t,pid)][0]+5) for pid in surv]);act=np.array([ps[pid][7] for pid in surv])/target
                                    a=prev/prev.sum();b=expo*rates;b/=b.sum()
                                    absence.append(dict(year=yr,contest=gid,date=date,team=t,absent_n=len(absent),past_share=sum(ww[pid] for pid in absent),n_survivors=len(surv),l1_base=float(np.abs(a-act).sum()),l1_exposure=float(np.abs(b-act).sum())))
                        # conditional known actual units: compare prior team rate to player adjusted on-court residual.
                        for ol,ot,dl,u in unitgame[(gid,t)]:
                            if min([ph[(t,pid)][0] for pid in ol]+[ph[(ot,pid)][2] for pid in dl])<50:continue
                            offadj=avg([resid[(t,pid)][0]/(resid[(t,pid)][1]+100) for pid in ol]);defadj=avg([resid[(ot,pid)][2]/(resid[(ot,pid)][3]+100) for pid in dl])
                            pred=np.clip(pool+offadj+defadj,0,1);act=u[1]/u[0]
                            linecases.append(dict(year=yr,contest=gid,date=date,n=int(u[0]),base_abs=abs(act-pool),player_abs=abs(act-pred),base_mse=(act-pool)**2,player_mse=(act-pred)**2))
                # update after date; residual vs prior team means if mature
                ob=sum(v[1] for v in own)/sum(v[0] for v in own) if own else .21
                db=sum(v[1] for v in dh[t])/sum(v[0] for v in dh[t]) if dh[t] else .21
                updates.append((gid,t,o,z,ps,ob,db))
            for gid,t,o,z,ps,ob,db in updates:
                th[t].append(z);dh[o].append(z);recent[t].append(ps)
                for pid,a in ps.items():ph[(t,pid)]+=a;resid[(t,pid)]+=[a[1]-ob*a[0],a[0],a[3]-db*a[2],a[2]]
        for (t,pid),z in ph.items():
            if z[0]+z[2]<50:continue
            b=resid[(t,pid)];profiles.append(dict(year=yr,team=t,player_id=pid,name=nmmap.get((t,pid),""),off_n=int(z[0]),def_n=int(z[2]),steal_transition=int(z[4]),dreb_transition=int(z[5]),half_assists=int(z[6]),half_attempts=int(z[7]),half_makes=int(z[8]),half_points=int(z[9]),trans_attempts=int(z[10]),trans_points=int(z[11]),blocks=int(z[12]),off_transition_residual=b[0]/(b[1]+100),def_transition_allowed_residual=b[2]/(b[3]+100)))
# paired fixed coverage. same 2024-25 train and disjoint calibration, both subsequent seasons transfer.
df=pd.DataFrame(teamcases);valid=df.groupby(["year","contest"]).size();keep=set(valid[valid.eq(2)].index);teamcases=[r for r in teamcases if (r["year"],r["contest"]) in keep]
train=[r for r in teamcases if r["year"]==2025 and r["date"]<="2025-01-15"];cal=[r for r in teamcases if r["year"]==2025 and r["date"]>"2025-01-15"]
metrics=[];coeff=[];ledger=[];heads={}
for target in ("transition","half_access","ppp","actual"):
    for mode in ("BASE","PLAYER_OFF","PLAYER_DEF","PLAYER_BOTH","INTERACTION"):
        def xf(r,mode=mode):
            p=r["player"];return r["base"]+(p[:10] if mode=="PLAYER_OFF" else p[10:20] if mode=="PLAYER_DEF" else p[:20] if mode=="PLAYER_BOTH" else p if mode=="INTERACTION" else [])
        f=fit([xf(r) for r in train],[r[target] for r in train],alpha=100);heads[(target,mode)]=f
        sc,est=f.steps[0][1],f.steps[1][1];coeff.append(dict(target=target,model=mode,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=est.coef_.tolist(),intercept=float(est.intercept_)))
        for yr in (2026,2027):
            te=[r for r in teamcases if r["year"]==yr];pred=f.predict([xf(r) for r in te]);y=np.array([r[target] for r in te])
            if target in ("transition","half_access"):pred=np.clip(pred,0,1)
            metrics.append(dict(year=yr,target=target,model=mode,n=len(te),mae=avg(abs(pred-y)),rmse=float(np.sqrt(avg((pred-y)**2)))))
            if yr==2027:
                for r,v in zip(te,pred):ledger.append(dict(game_id=r["game_id"],date=r["date"],team=r["team"],opp=r["opp"],home=r["home"],actual=r["actual"],target=target,model=mode,pred=float(v),coverage=r["coverage"],actual_target=r[target]))
for file,rows in (("current_cases",ledger),("current_features",[r for r in teamcases if r["year"]==2027]),("player_profiles",profiles),("absence_cases",absence),("lineup_cases",linecases)):
    pd.DataFrame(rows).to_json(O/(file+".jsonl"),orient="records",lines=True)
summary=dict(qa=qa,taxonomy=taxonomy,profile_counts={str(y):sum(r["year"]==y for r in profiles) for y in (2025,2026,2027)},lineup=[],absence=[],metrics=metrics,coefficients=coeff,train_sides=len(train),cal_sides=len(cal),limits="Source-defined possession and structurally valid provider lineups only; exact player identity and minutes not independently certified. Explicit event creator credits require prior and next lineup membership; assists only explicit Assist events, not unobserved creation. Defensive on-court residual association not individual causal suppression. Absence is observed missing participation, not pregame availability; conditional survivor roster is not pregame forecast. Historical D1/vintage uncertified; market blind; later dates reused.")
for yr in (2025,2026,2027):
    z=[r for r in linecases if r["year"]==yr];w=np.array([r["n"] for r in z]);summary["lineup"].append(dict(year=yr,groups=len(z),possessions=int(w.sum()),base_mae=float(np.average([r["base_abs"] for r in z],weights=w)),player_mae=float(np.average([r["player_abs"] for r in z],weights=w)),base_mse=float(np.average([r["base_mse"] for r in z],weights=w)),player_mse=float(np.average([r["player_mse"] for r in z],weights=w))))
    z=[r for r in absence if r["year"]==yr];summary["absence"].append(dict(year=yr,n=len(z),base_l1=avg([r["l1_base"] for r in z]) if z else None,exposure_l1=avg([r["l1_exposure"] for r in z]) if z else None))
(O/"summary.json").write_text(json.dumps(summary,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
print(json.dumps({k:summary[k] for k in ("qa","profile_counts","lineup","absence","metrics","train_sides")},default=str))
