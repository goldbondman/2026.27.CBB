"""R082 independent market-free research shadows. No champion weight changes.
Input JSON: {retrieved_at, eligibility_ids:[int], games:[{game_id,date,tipoff_utc,
neutral,home:{id,points,pace},away:{id,points,pace},available_at}], targets:[{game_id,date,
tipoff_utc,neutral,home_id,away_id}], cutoff_utc}. All scores must be final.
pace = game possessions normalized to 40 minutes; possessions for efficiency supplied
as game_possessions (actual duration). Missing availability blocks prospective mode.
Historical replay mode is explicitly exploratory, never prospective.
"""
from __future__ import annotations
import argparse, datetime as dt, json, math, statistics as st
from collections import defaultdict
from zoneinfo import ZoneInfo
VERSION="R082_SHADOW_V1"
SCALE=1.5042410974272178
COEFS={"OMI_OFFENSE":(-.30475880693587193,.9503066621414875,.22502919549878114,2.8919037011551896),
       "ACCESS_3P":(-.3047588069358718,-.9839749645620514,-.20831883578829205,1.7726624052467106)}
def utc(s):
    t=dt.datetime.fromisoformat(str(s).replace("Z","+00:00"))
    if t.tzinfo is None: raise ValueError("timezone required")
    return t.astimezone(dt.timezone.utc)
def mean(xs): return st.mean(xs) if xs else 0.
def day(s): return utc(s).astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat()
def check_keys(obj, allowed):
    if set(obj)-set(allowed): raise ValueError("unexpected/non-allowlisted field: "+str(set(obj)-set(allowed)))
def history(games, target_date, cutoff=None, prospective=False):
    H=defaultdict(list); seen=set()
    for g in games:
        check_keys(g,["game_id","date","tipoff_utc","neutral","home","away","game_possessions","available_at"])
        if g["game_id"] in seen: raise ValueError("duplicate game")
        seen.add(g["game_id"])
        if g["date"]>=target_date: continue
        if prospective and (not g.get("available_at") or utc(g["available_at"])>cutoff): continue
        if cutoff and utc(g["tipoff_utc"])>=cutoff: continue
        p=float(g["game_possessions"])
        if not math.isfinite(p) or p<=0 or type(g["neutral"]) is not bool: raise ValueError("invalid game")
        h,a=g["home"],g["away"]
        for t in (h,a): check_keys(t,["id","points","pace"])
        if h["id"]==a["id"] or h["points"]==a["points"]: raise ValueError("invalid final")
        for t,o,sgn in [(h,a,1),(a,h,-1)]:
            if not all(math.isfinite(float(t[k])) and float(t[k])>0 for k in ("points","pace")):raise ValueError("invalid box")
            v=0 if g["neutral"] else 1.35*sgn
            H[t["id"]].append({"date":g["date"],"gid":g["game_id"],"opp":o["id"],"o":100*t["points"]/p,"d":100*o["points"]/p,"pace":t["pace"],"vo":100*(t["points"]-v)/p,"vd":100*(o["points"]+v)/p})
    for z in H.values():z.sort(key=lambda r:(r["date"],r["gid"]))
    return H
def filter_d1(H,eligible):
    return {t:[r for r in z if r["opp"] in eligible] for t,z in H.items() if t in eligible and any(r["opp"] in eligible for r in z)}
def network(H,window=0):
    mu=mean([r["o"] for z in H.values() for r in z]);O={t:0. for t in H};D=O.copy()
    for _ in range(3):
        o={};d={}
        for t,z in H.items():
            z=z[-window:] if window else z
            o[t]=sum(r["o"]-mu-D.get(r["opp"],0) for r in z)/(len(z)+5)
            d[t]=sum(r["d"]-mu-O.get(r["opp"],0) for r in z)/(len(z)+5)
        O,D=o,d
    return mu,O,D
def path(H,t,depth,ex,mu):
    z=[r for r in H.get(t,[]) if r["opp"] not in ex][-10:]
    if not z:return 0.,0.
    k=min(5,len(z));o=d=0.
    for i,r in enumerate(z):
        w=.5/len(z)+(.5/k if i>=len(z)-k else 0.)
        oo,dd=path(H,r["opp"],depth-1,ex|{t},mu) if depth else (0.,0.)
        o+=w*(r["vo"]-mu-dd);d+=w*(r["vd"]-mu-oo)
    return o*len(z)/(len(z)+3),d*len(z)/(len(z)+3)
def score(N,h,a,P,ha):
    mu,O,D=N
    return [(mu+O.get(h,0)+D.get(a,0))*P/100+ha,(mu+O.get(a,0)+D.get(h,0))*P/100-ha]
def pack(p):
    h,a=p
    return {"home_score":h,"away_score":a,"home_margin":h-a,"total":h+a}
def expand(p,k): 
    t=sum(p);m=(p[0]-p[1])*k
    return [(t+m)/2,(t-m)/2]
def score_target(games,eligible,t,cutoff=None,prospective=False):
    check_keys(t,["game_id","date","tipoff_utc","neutral","home_id","away_id"])
    h,a=t["home_id"],t["away_id"]
    if h==a or type(t["neutral"]) is not bool:raise ValueError("bad target")
    if h not in eligible or a not in eligible:return {"status":"BLOCKED_D1_ELIGIBILITY"}
    if prospective and (cutoff is None or cutoff>=utc(t["tipoff_utc"])):return {"status":"BLOCKED_POST_TIP_OR_CUTOFF"}
    if prospective and any(g["date"]<t["date"] and not g.get("available_at") for g in games):return {"status":"BLOCKED_UNKNOWN_HISTORY_VINTAGE"}
    H=history(games,t["date"],cutoff,prospective);D=filter_d1(H,eligible)
    nh,na=len(H.get(h,[])),len(H.get(a,[]));dh,da=len(D.get(h,[])),len(D.get(a,[]))
    if min(nh,na)<3 or not D:return {"status":"BLOCKED_PRIOR_COVERAGE","all_n":[nh,na],"d1_n":[dh,da]}
    P=(mean([r["pace"] for r in H[h]])+mean([r["pace"] for r in H[a]]))/2
    ha=0 if t["neutral"] else 1.35
    base=score(network(D),h,a,P,ha); recent=score(network(D,3),h,a,P,ha)
    # Keep baseline margin; total-only recency has zero effect on winner/margin.
    total=.75*sum(base)+.25*sum(recent);m=base[0]-base[1]
    mu,_,_=network(D);oh=path(D,h,3,set(),mu);oa=path(D,a,3,set(),mu)
    Pd=(mean([r["pace"] for r in (D.get(h) or H[h])[-10:]])+mean([r["pace"] for r in (D.get(a) or H[a])[-10:]]))/2
    rec=[(mu+oh[0]+oa[1])*Pd/100+ha,(mu+oa[0]+oh[1])*Pd/100-ha]
    return {"status":"SHADOW_ONLY_LOW_D1_COVERAGE" if min(dh,da)<3 else "SHADOW_ONLY",
            "all_n":[nh,na],"d1_n":[dh,da],"pace":P,"path_pace":Pd,
            "models":{"R082_ALL_OPP_CONTROL":pack(score(network(H),h,a,P,ha)),
                      "R082_D1_FULL":pack(base),"R082_BLOWOUT_SCALE":pack(expand(base,SCALE)),
                      "R082_TOTAL_L3_25":pack([(total+m)/2,(total-m)/2]),
                      "R082_REC8_PATH_DIRECT":pack(rec)}}
def residual_shadow(base,kind,features):
    """Only R080 all-opponent baseline + exact R080 features. Never apply to D1 or PF4."""
    if kind not in COEFS or len(features)!=2 or any(x is None or not math.isfinite(x) for x in features):return None
    b,c,mu,sd=COEFS[kind]
    return pack([base[i]+b+c*(features[i]-mu)/sd for i in range(2)])
def main():
    p=argparse.ArgumentParser();p.add_argument("input");p.add_argument("output");p.add_argument("--replay",action="store_true");a=p.parse_args()
    d=json.load(open(a.input));check_keys(d,["retrieved_at","eligibility_ids","games","targets","cutoff_utc"])
    cutoff=utc(d["cutoff_utc"])
    if not a.replay and utc(d["retrieved_at"])>cutoff:raise ValueError("snapshot after cutoff")
    out=[]
    for t in d["targets"]:
        v=score_target(d["games"],set(d["eligibility_ids"]),t,cutoff if not a.replay else None,not a.replay)
        out.append({"game_id":t["game_id"],"cutoff_utc":d["cutoff_utc"],"version":VERSION,"mode":"HISTORICAL_REPLAY" if a.replay else "PROSPECTIVE_CANDIDATE_NOT_FROZEN",**v})
    json.dump(out,open(a.output,"w"),indent=2,allow_nan=False)
if __name__=="__main__":main()

