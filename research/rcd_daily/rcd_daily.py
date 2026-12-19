"""Fixed RCD research shadow. Read only frozen R082 and hashed final-game stage. No market input."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone,timedelta
import argparse,json,hashlib,math
import numpy as np
import ncaab_r082_shadow as r082
ROOT=Path(__file__).resolve().parent
metrics=['3pa100','2pa100','fta100','3p_pct','2p_pct','ft_pct','orb_pct','tov100','ast_pct','efg_pct']
K=len(metrics); WINS=[0,3,5,8]
MIN_GAMES=3; TRAIN_END='2026-11-29'; VAL_END='2026-12-06'
# Counts/rates: numerator / opportunity denominator *100.
def nums(r,o,p):
    return np.array([r['three_pa'],r['fga']-r['three_pa'],r['fta'],r['three_pm'],r['fgm']-r['three_pm'],r['ftm'],r['orb'],r['tov'],r['ast'],r['fgm']+.5*r['three_pm']],float),np.array([p,p,p,r['three_pa'],r['fga']-r['three_pa'],r['fta'],r['orb']+o['drb'],p,r['fgm'],r['fga']],float)
def ra(n,d):return np.divide(100*n,d,out=np.full_like(n,np.nan,dtype=float),where=d>0)
def sums(n,d):
    return np.sum(n,axis=0),np.sum(d,axis=0)
def safe(x,default=0):return np.nan_to_num(x,nan=default,posinf=default,neginf=default)
def part(date):return 'train' if date<=TRAIN_END else ('validation' if date<=VAL_END else 'test')
def dumps(x,path):path.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
def stats(hist,ti,T):
    ids=np.array([ti[t] for g in hist for t in (g['h'],g['a'])],int)
    opp=np.array([ti[t] for g in hist for t in (g['a'],g['h'])],int)
    N=np.concatenate([g['n'] for g in hist]);D=np.concatenate([g['d'] for g in hist])
    R=ra(N,D);mu=ra(N.sum(0),D.sum(0));med=np.maximum(np.median(D,axis=0),1)
    # Both opportunity and conversion weights depend on denominator exposure.
    w=D/med; y=safe(R-mu); priorN=np.zeros((T,K));priorD=np.zeros((T,K));allowN=np.zeros((T,K));allowD=np.zeros((T,K))
    np.add.at(priorN,ids,N);np.add.at(priorD,ids,D);np.add.at(allowN,opp,N);np.add.at(allowD,opp,D)
    prior_den=5*med
    rawO=ra(priorN+prior_den*mu/100,priorD+prior_den)
    rawD=ra(allowN+prior_den*mu/100,allowD+prior_den)
    ow=np.zeros((T,K));dw=np.zeros((T,K));np.add.at(ow,ids,w);np.add.at(dw,opp,w)
    O=np.zeros((T,K)); A=O.copy()
    for _ in range(3):
        no=np.zeros_like(O);na=np.zeros_like(A)
        np.add.at(no,ids,w*(y-A[opp]));np.add.at(na,opp,w*(y-O[ids]))
        O=no/(ow+5);A=na/(dw+5)
    return mu,rawO,rawD,O,A
# Prior-only direct residuals, one side entry per game. Denominator weights and shrink by 3 games.
def trend(t,prev):
    rows=prev[t];out=[]
    for w in WINS:
        z=rows[-w:] if w else rows
        for side in ('off','def'):
            if not z:out.extend([0.]*K);continue
            d=np.stack([r[side+'d'] for r in z]);v=np.stack([r[side] for r in z])
            num=(d*safe(v)).sum(0);den=d.sum(0)
            shrink=len(z)/(len(z)+3)
            out.extend(safe(np.divide(num,den,out=np.zeros(K),where=den>0))*shrink)
    return np.array(out)
tnames=[f'{w if w else "S"}_{s}_{m}' for w in WINS for s in ['off','def'] for m in metrics]
def graph_rate(mu,O,A,h,a):
    z=mu+O[h]+A[a]
    for j in [3,4,5,6,8,9]:z[j]=np.clip(z[j],0,100)
    for j in [0,1,2,7]:z[j]=max(z[j],0)
    return z
def pp(r):return np.array([3*r[0]*r[3]/100,2*r[1]*r[4]/100,r[2]*r[5]/100])

VERSION="RCD_V0.1_FIXED_WEIGHTS"
MODEL_KEYS=("RCD_NETWORK","RCD_COMBINED","RCD_DELTA","CALIBRATION_ONLY","RCD_GRAPH_SCORE")
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def write_new(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as f:json.dump(obj,f,indent=2,allow_nan=False)
    assert load(path)==obj
def stage_inputs(stage,frozen):
    m=load(stage/"manifest.json")
    assert m["scoreboard_through"]>=str(datetime.fromisoformat(frozen["date"]).date()-timedelta(days=1)) and not m.get("scoreboard_errors")
    assert m["retrieved_at"]==frozen["source_manifest_timestamp"]
    for name,h in frozen["source_hashes"].items():assert digest(stage/name)==h, name
    groups=defaultdict(list);scores=[]
    for i in range(m["chunks"]):
        for z in load(stage/f"team_{i:03}.json"):groups[z["game_id"]].append(z)
    for i in range(m["score_chunks"]):scores.extend(load(stage/f"score_{i:03}.json"))
    assert len(scores)==m["scoreboard_finals"]
    bad={r["game"] for r in m.get("score_conflicts",[])}|{r["game"] for r in m.get("quarantined",[])}
    allg=[];g1=[];ex={};eligible=set(frozen["membership_ids"])
    for s in scores:
        gid=s["game_id"]
        if s["date"]>=frozen["date"]:continue
        try:
            z=groups.get(gid,[]);assert gid not in bad and len(z)==2
            h,a=sorted(z,key=lambda r:r["home_away"],reverse=True)
            assert h["home_away"]=="home" and a["home_away"]=="away"
            assert h["team_id"]==s["home_id"] and a["team_id"]==s["away_id"]
            assert h["opponent_id"]==a["team_id"] and a["opponent_id"]==h["team_id"]
            assert h["points"]==s["home_score"]==a["opp_points"] and a["points"]==s["away_score"]==h["opp_points"]
            assert type(s["neutral"]) is bool and s["neutral"]==h["neutral_site"]==a["neutral_site"]
            assert h["overtime_periods"]==a["overtime_periods"]==s["ot"] and s["venue"]
            for r in (h,a):
                assert 2*r["fgm"]+r["three_pm"]+r["ftm"]==r["points"]
                assert all(r[k]>=0 for k in ("fga","orb","tov","fta"))
            p=sum(r["fga"]-r["orb"]+r["tov"]+.475*r["fta"] for r in (h,a))/2;assert p>0
            P=p*40/(40+5*s["ot"])
            g=dict(game_id=gid,date=s["date"],tipoff_utc=s["tipoff_utc"],neutral=s["neutral"],game_possessions=p,available_at=frozen["source_observed_utc"],home=dict(id=h["team_id"],points=h["points"],pace=P),away=dict(id=a["team_id"],points=a["points"],pace=P))
            allg.append(g)
            if h["team_id"] in eligible and a["team_id"] in eligible:
                hn,hd=nums(h,a,p);an,ad=nums(a,h,p)
                g1.append(dict(g,h=h["team_id"],a=a["team_id"],n=np.stack([hn,an]),d=np.stack([hd,ad])))
        except (AssertionError,KeyError,ValueError,TypeError):ex[str(gid)]="PAIR_OR_FINAL_QA"
    assert len(allg)==frozen["historical_games"] and ex==frozen["excluded"]
    return allg,sorted(g1,key=lambda g:(g["date"],g["game_id"]))
def predictions(frozen,stage,weights):
    allg,games=stage_inputs(stage,frozen);eligible=set(frozen["membership_ids"]);ti={t:i for i,t in enumerate(sorted(eligible))};T=len(ti)
    hist=[];bydate=defaultdict(list);prev=defaultdict(list);team_n=defaultdict(int)
    for g in games:bydate[g["date"]].append(g)
    for date,batch in sorted(bydate.items()):
        if hist:
            mu,rawO,rawD,O,A=stats(hist,ti,T)
            for g in batch:
                actual=ra(g["n"],g["d"])
                for i,(t,o) in enumerate([(g["h"],g["a"]),(g["a"],g["h"])]):
                    y=ti[o];prev[t].append({"off":actual[i]-rawD[y],"def":actual[1-i]-rawO[y],"offd":g["d"][i],"defd":g["d"][1-i]})
        for g in batch:team_n[g["h"]]+=1;team_n[g["a"]]+=1
        hist.extend(batch)
    mu,rawO,rawD,O,A=stats(hist,ti,T)
    H=r082.history(allg,frozen["date"]); D=r082.filter_d1(H,eligible);net=r082.network(D)
    def side(t,o,rt,ro,gr,bscore,P):
        it,io=ti[t],ti[o];off=rt.reshape(4,2,K)[:,0,:];de=ro.reshape(4,2,K)[:,1,:]
        direct=np.r_[off.ravel(),de.ravel(),(off+de).ravel(),(off*de).ravel()]
        grfeat=np.r_[O[it],A[io],O[it]*A[io],gr-mu,pp(gr)-pp(mu),bscore,P,team_n[t],team_n[o]]
        return direct,grfeat
    import capability
    cfg=load(ROOT/"config.json")
    out=[]
    for row in frozen["rows"]:
        if "models" not in row:continue
        t=row["target"];h,a=t["home_id"],t["away_id"];ha=0 if t["neutral"] else 1.35
        if min(team_n[h],team_n[a])<3:continue
        P=(r082.mean([r["pace"] for r in H[h]])+r082.mean([r["pace"] for r in H[a]]))/2
        b=np.array(r082.score(net,h,a,P,ha));fb=row["models"]["R082_D1_FULL"];eps=max(abs(b[0]-fb["home_score"]),abs(b[1]-fb["away_score"]))
        assert eps<1e-9
        gh,ga=graph_rate(mu,O,A,ti[h],ti[a]),graph_rate(mu,O,A,ti[a],ti[h]);th,ta=trend(h,prev),trend(a,prev)
        hd,hg=side(h,a,th,ta,gh,b[0],P);ad,ag=side(a,h,ta,th,ga,b[1],P)
        graphscore=np.array([pp(gh).sum()*P/100+ha,pp(ga).sum()*P/100-ha])
        result={**t,"mode":"PROSPECTIVE_RCD_RESEARCH_SHADOW","D1_FULL_home":b[0],"D1_FULL_away":b[1],"frozen_baseline_max_abs_error":eps,"RCD_GRAPH_SCORE_home":graphscore[0],"RCD_GRAPH_SCORE_away":graphscore[1]}
        for variant,keys in [("CALIBRATION_ONLY",[]),("RCD_DELTA",["direct"]),("RCD_NETWORK",["network"]),("RCD_COMBINED",["direct","network"])]:
            hs=np.r_[hd if "direct" in keys else [],hg if "network" in keys else []];aw=np.r_[ad if "direct" in keys else [],ag if "network" in keys else []]
            diff=hs-aw;avg=(hs+aw)/2;nm=b[0]-b[1];nt=b.sum();pred=[]
            for name,v,x in [("margin",nm,np.r_[diff,nm,float(not t["neutral"])]),("total",nt,np.r_[avg,np.abs(diff),nt])]:
                m=weights[variant+"_"+name];pred.append(float(v+np.dot((x-np.array(m["mean"]))/np.array(m["scale"]),np.array(m["coef"]))+m["intercept"]))
            result[variant+"_home"]=(pred[1]+pred[0])/2;result[variant+"_away"]=(pred[1]-pred[0])/2
        sides=[capability.inputs(mu,O,A,ti[h],ti[a],th,ta),capability.inputs(mu,O,A,ti[a],ti[h],ta,th)]
        result["p90_v1"]=capability.probabilities(sides,b,cfg)
        # Hybrid candidates use same pregame snapshots as the original shadows.
        tempo=load(ROOT/"tempo.json")
        xx=[]
        for who,side_data in zip((h,a),sides):
            rates=(side_data[1:,:8]*np.array([1,1,1,1,1,1,1,-1])).ravel()
            pace=np.array([q["pace"] for q in D[who]])
            xx.append(np.r_[rates,pace.mean(),pace[-3:].mean(),pace.std()])
        xx=np.stack(xx)
        features=np.r_[b.sum(),xx.sum(0),abs(xx[0]-xx[1])]
        total=b.sum()+tempo["bias"]+np.dot(features[tempo["ind"]],tempo["coef"])
        margin=result["RCD_NETWORK_home"]-result["RCD_NETWORK_away"]
        result["HYBRID_TEMPO_V1_home"]=(total+margin)/2
        result["HYBRID_TEMPO_V1_away"]=(total-margin)/2
        for suffix in ("_home","_away"):
            result["HYBRID_BLEND_V1"+suffix]=(result["RCD_NETWORK"+suffix]+result["RCD_COMBINED"+suffix])/2
        out.append(result)
    return out,len(allg),len(games)
def main():
    p=argparse.ArgumentParser();p.add_argument("--stage",required=True,type=Path);p.add_argument("--r082",required=True,type=Path);p.add_argument("--output",required=True,type=Path);p.add_argument("--weights",type=Path,default=ROOT/"fitted_linear_models.json");p.add_argument("--verify-replay",action="store_true");a=p.parse_args()
    cut=datetime.now(timezone.utc);f=load(a.r082);assert f["certification"]=="RESEARCH_CANDIDATE_ONLY_NO_CHAMPION_PARITY_NO_MARKET_REVEAL"
    if not a.verify_replay:assert r082.day(cut)>=f["date"] and r082.day(cut)==f["date"] and r082.utc(f["completed_utc"])<=cut
    rows,n,d=predictions(f,a.stage,load(a.weights));end=datetime.now(timezone.utc)
    ready=[r for r in rows if r082.utc(r["tipoff_utc"])>end+timedelta(minutes=5)]
    if a.verify_replay:
        ready=rows
        for r in ready:r["mode"]="HISTORICAL_REPLAY_NOT_GRADEABLE"
    out=dict(date=f["date"],version=VERSION,status="HISTORICAL_REPLAY_NOT_GRADEABLE" if a.verify_replay else "RESEARCH_SHADOW_NOT_CHAMPION",cutoff_utc=cut.isoformat(),completed_utc=end.isoformat(),source_manifest_timestamp=f["source_manifest_timestamp"],source_hashes=f["source_hashes"],historical_games=n,D1_games=d,tempo_sha256=digest(ROOT/"tempo.json"),p90_sha256=digest(ROOT/"config.json"),fixed_weights_sha256=digest(a.weights),original_R082_cutoff=f["cutoff_utc"],r082_receipt_sha256=digest(a.r082),forecasted=len(ready),blocked=len(f["rows"])-len(ready),rows=ready)
    write_new(a.output,out);print("RCD",out["status"],len(ready),"of",len(f["rows"]))
if __name__=="__main__":main()
