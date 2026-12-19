"""Independent settlement from frozen R082/RCD receipts and official final-score staging.
First eligible freeze per game/model/version wins. Never score a replay as a forecast.
"""
import argparse,csv,json,hashlib,math
from collections import defaultdict
from pathlib import Path
from datetime import datetime,timedelta,timezone
RCD_HASH="8b349a4403fb391bdc44b3bea592783f9e87d6cd819aae22e325c597c7c89e7d"
RCD=("RCD_NETWORK","RCD_COMBINED","RCD_DELTA","CALIBRATION_ONLY","RCD_GRAPH_SCORE")
def ts(s):
    d=datetime.fromisoformat(s.replace("Z","+00:00"));assert d.tzinfo is not None;return d
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p,o):
    with p.open("x") as f:json.dump(o,f,indent=2,allow_nan=False)
def write_csv(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("x",newline="") as f:
        if fields:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def sign(x):return 1 if x>1e-9 else (-1 if x< -1e-9 else 0)
def valid_score(h,a):return all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0 for x in (h,a))
def collect(registry):
    receipts=[];rejected=[];targets={}
    for p in sorted(registry.glob("*.json")):
        try:r=read(p)
        except Exception as e:rejected.append({"file":p.name,"reason":"invalid JSON"});continue
        if not isinstance(r,dict) or not isinstance(r.get("rows"),list):continue
        if r.get("certification")=="RESEARCH_CANDIDATE_ONLY_NO_CHAMPION_PARITY_NO_MARKET_REVEAL":
            for z in r["rows"]:
                if "models" not in z:continue
                t=z["target"];key=t["game_id"]
                assert key not in targets or all(targets[key][k]==t[k] for k in ("home_id","away_id","date","tipoff_utc","neutral")),f"target disagreement {key}"
                targets[key]=t
            receipts.append((p,r,"R082"))
        elif r.get("status")=="RESEARCH_SHADOW_NOT_CHAMPION" and r.get("version")=="RCD_V0.1_FIXED_WEIGHTS":
            receipts.append((p,r,"RCD"))
    first={}
    for p,r,typ in receipts:
        try:
            cut=ts(r["cutoff_utc"]);end=ts(r["completed_utc"]);assert cut<=end
            assert ts(r["source_manifest_timestamp"])<=cut
            if typ=="RCD":assert r.get("fixed_weights_sha256")==RCD_HASH
            assert r["forecasted"]==sum("models" in z for z in r["rows"]) if typ=="R082" else r["forecasted"]==len(r["rows"])
        except (AssertionError,KeyError,ValueError,TypeError):
            rejected.append({"file":p.name,"reason":"invalid receipt metadata"});continue
        for z in r["rows"]:
            try:
                if typ=="R082":
                    if "models" not in z:continue
                    assert z["status"] in ("SHADOW_ONLY","SHADOW_ONLY_LOW_D1_COVERAGE")
                    t=z["target"];models={k:(v["home_score"],v["away_score"]) for k,v in z["models"].items()}
                else:
                    assert z["mode"]=="PROSPECTIVE_RCD_RESEARCH_SHADOW"
                    t=targets[z["game_id"]];assert all(z[k]==t[k] for k in ("home_id","away_id","date","tipoff_utc"))
                    assert all(k+"_home" in z and k+"_away" in z for k in RCD)
                    models={k:(z[k+"_home"],z[k+"_away"]) for k in RCD}
                    if r.get("tempo_sha256")=="895359787acf0f52f51e65687455a0d56d564c10551f173d32f389a1b292424b":
                        for key in ("HYBRID_TEMPO_V1","HYBRID_BLEND_V1"):
                            if key+"_home" in z and key+"_away" in z:
                                models[key]=(z[key+"_home"],z[key+"_away"])
                assert end+timedelta(minutes=5)<ts(t["tipoff_utc"])
                assert t["date"]==r["date"]
                assert all(valid_score(h,a) for h,a in models.values())
            except (AssertionError,KeyError,ValueError,TypeError):
                rejected.append({"file":p.name,"game_id":z.get("game_id",z.get("target",{}).get("game_id")),"reason":"invalid or late forecast"});continue
            for k,(h,a) in models.items():
                key=(t["game_id"],k,r["version"])
                item=dict(t,model=k,model_version=r["version"],freeze_utc=end.isoformat(),receipt_file=p.name,receipt_sha256=digest(p),home_score=h,away_score=a,margin=h-a,total=h+a)
                if k=="RCD_NETWORK" and r.get("p90_sha256")=="154cb5df2a1e53dc383ffe251df5d22c65983446cd3b685c696d8e8f2d4629db":
                    probs=z.get("p90_v1",{})
                    for label in ("score","joint"):
                        pair=probs.get(label,[])
                        if len(pair)==2 and all(0<=x<=1 for x in pair):
                            item["p90_"+label+"_home"],item["p90_"+label+"_away"]=pair
                prev=first.get(key)
                if prev and ts(prev["freeze_utc"])==end:
                    assert (h,a)==(prev["home_score"],prev["away_score"]),"conflicting simultaneous freeze"
                if prev is None or end<ts(prev["freeze_utc"]):first[key]=item
    return list(first.values()),rejected
def finals(stage):
    m=read(stage/"manifest.json");assert not m.get("scoreboard_errors")
    bad={x["game"] for k in ("quarantined","score_conflicts") for x in m.get(k,[])}
    teams=defaultdict(list)
    for i in range(m["chunks"]):
        for z in read(stage/f"team_{i:03}.json"):teams[z["game_id"]].append(z)
    out={};seen=set()
    for i in range(m["score_chunks"]):
        for s in read(stage/f"score_{i:03}.json"):
            gid=s["game_id"];assert gid not in seen;seen.add(gid)
            try:
                assert gid not in bad and s["date"]<=m["scoreboard_through"];z=teams[gid];assert len(z)==2
                h,a=sorted(z,key=lambda r:r["home_away"],reverse=True)
                assert h["home_away"]=="home" and a["home_away"]=="away"
                assert h["team_id"]==s["home_id"] and a["team_id"]==s["away_id"]
                assert h["opponent_id"]==a["team_id"] and a["opponent_id"]==h["team_id"]
                assert h["points"]==s["home_score"]==a["opp_points"] and a["points"]==s["away_score"]==h["opp_points"] and h["points"]!=a["points"]
                assert h["neutral_site"]==a["neutral_site"]==s["neutral"]
                assert h["overtime_periods"]==a["overtime_periods"]==s["ot"]
                for v in (h,a):assert 2*v["fgm"]+v["three_pm"]+v["ftm"]==v["points"]
                out[gid]=s
            except (AssertionError,KeyError,TypeError):pass
    assert len(seen)==m["scoreboard_finals"]
    return out,m
def metrics(rows):
    good=[r for r in rows if r["settlement_status"]=="SETTLED"]
    n=len(good);d={"forecasted":len(rows),"settled":n,"pending":len(rows)-n}
    if n:
        d.update(winner_accuracy=sum(x["winner_correct"] for x in good)/n,margin_mae=sum(x["margin_abs_error"] for x in good)/n,total_mae=sum(x["total_abs_error"] for x in good)/n,score_mae=sum(x["score_abs_error"] for x in good)/n,signed_home_margin_error=sum(x["margin_signed_error"] for x in good)/n)
    ats=[r for r in good if r.get("ats_result") in ("WIN","LOSS","PUSH")]
    ou=[r for r in good if r.get("ou_result") in ("WIN","LOSS","PUSH")]
    for tag,z in (("ats",ats),("ou",ou)):
        d.update({tag+"_"+v.lower():sum(r[tag+"_result"]==v for r in z) for v in ("WIN","LOSS","PUSH")})
    return d
def settle(forecasts,official,m,markets=None):
    rows=[]
    for f in forecasts:
        r=dict(f);s=official.get(f["game_id"])
        if s is None:
            r["settlement_status"]="PENDING" if f["date"]>m["scoreboard_through"] else "MISSING_OR_QUARANTINED_FINAL";rows.append(r);continue
        if any(s[k]!=f[k] for k in ("date","home_id","away_id","neutral")):
            r["settlement_status"]="IDENTITY_MISMATCH";rows.append(r);continue
        h,a=s["home_score"],s["away_score"];margin=h-a;total=h+a
        r.update(settlement_status="SETTLED",actual_home=h,actual_away=a,actual_margin=margin,actual_total=total,winner_correct=int(sign(f["margin"])==sign(margin)),margin_abs_error=abs(f["margin"]-margin),total_abs_error=abs(f["total"]-total),score_abs_error=(abs(f["home_score"]-h)+abs(f["away_score"]-a))/2,margin_signed_error=f["margin"]-margin)
        if markets and f["game_id"] in markets:
            q=markets[f["game_id"]]
            try:
                assert q["game_id"]==f["game_id"] and q["home_id"]==f["home_id"] and q["away_id"]==f["away_id"] and q["source"]
                assert ts(f["freeze_utc"])<=ts(q["observed_utc"])<ts(f["tipoff_utc"])
                for label,projected,actual in [("ats",f["margin"]+q["home_spread"],margin+q["home_spread"]),("ou",f["total"]-q["total"],total-q["total"])]:
                    assert math.isfinite(projected) and math.isfinite(actual)
                    r[label+"_result"]="PASS" if not sign(projected) else ("PUSH" if not sign(actual) else ("WIN" if sign(projected)==sign(actual) else "LOSS"))
                r["market_source"]=q["source"];r["market_observed_utc"]=q["observed_utc"];r["home_spread"]=q["home_spread"];r["market_total"]=q["total"]
            except (AssertionError,ValueError,TypeError,KeyError):r["market_rejection"]="UNVERIFIED_OR_NOT_POST_FREEZE"
        rows.append(r)
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",type=Path,required=True);p.add_argument("--stage",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--markets",type=Path);a=p.parse_args()
    f,rejected=collect(a.registry);official,m=finals(a.stage)
    markets=None
    if a.markets:
        items=read(a.markets);markets={r["game_id"]:r for r in items};assert len(markets)==len(items)
    rows=settle(f,official,m,markets)
    by=defaultdict(list);days=defaultdict(list)
    for r in rows:by[(r["model"],r["model_version"])].append(r);days[(r["date"],r["model"],r["model_version"])].append(r)
    summary=[dict(model=k[0],version=k[1],**metrics(v)) for k,v in sorted(by.items())];daily=[dict(date=k[0],model=k[1],version=k[2],**metrics(v)) for k,v in sorted(days.items())]
    # Matched comparison restricts exactly to same game IDs where all three are settled.
    models=("R082_D1_FULL","RCD_NETWORK","RCD_COMBINED");pools={k:{r["game_id"]:r for r in rows if r["model"]==k and r["settlement_status"]=="SETTLED"} for k in models}
    common=set.intersection(*(set(v) for v in pools.values()));matched=[dict(model=k,**metrics([pools[k][g] for g in sorted(common)])) for k in models]
    a.output.mkdir(parents=True,exist_ok=False);write_csv(a.output/"game_model_ledger.csv",rows);write_csv(a.output/"model_totals.csv",summary);write_csv(a.output/"daily_model_totals.csv",daily);write_csv(a.output/"matched_rcd_vs_baseline.csv",matched)
    write_json(a.output/"settlement_receipt.json",dict(completed_utc=datetime.now(timezone.utc).isoformat(),source_manifest_sha256=digest(a.stage/"manifest.json"),receipt_files={z["receipt_file"]:z["receipt_sha256"] for z in rows},scoreboard_through=m["scoreboard_through"],market_input_sha256=digest(a.markets) if a.markets else None,rows=len(rows),rejected=rejected,scorecards=summary,matched_games=len(common)))
    comparison=[]
    for model in ("RCD_NETWORK","RCD_COMBINED","HYBRID_TEMPO_V1","HYBRID_BLEND_V1"):
        comparison.append({r["game_id"]:r for r in rows if r["model"]==model and r["settlement_status"]=="SETTLED"})
    matched_ids=set.intersection(*(set(pool) for pool in comparison))
    write_json(a.output/"matched_hybrids.json",dict(game_ids=sorted(matched_ids),metrics=[dict(model=pool[next(iter(matched_ids))]["model"],**metrics([pool[g] for g in sorted(matched_ids)])) for pool in comparison if matched_ids]))
    risk=[]
    for row in rows:
        if row["settlement_status"]!="SETTLED":continue
        for side in ("home","away"):
            if all("p90_"+k+"_"+side in row for k in ("score","joint")):
                y=int(row["actual_"+side]>=90)
                risk.append(dict(game_id=row["game_id"],side=side,actual90=y,**{k:(row["p90_"+k+"_"+side]-y)**2 for k in ("score","joint")}))
    write_json(a.output/"p90_brier.json",dict(team_games=len(risk),events=sum(r["actual90"] for r in risk),brier={k:sum(r[k] for r in risk)/len(risk) if risk else None for k in ("score","joint")},rows=risk))
    print(json.dumps(dict(scoreboard_through=m["scoreboard_through"],forecast_rows=len(rows),matched_games=len(common),model_totals=summary),indent=2))
if __name__=="__main__":main()
