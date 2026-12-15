"""Isolated R082 input adapter; no odds or external projections retained."""
import argparse, datetime as dt, hashlib, json, pathlib, urllib.request
from collections import defaultdict
from zoneinfo import ZoneInfo
from ncaab_r082_shadow import score_target, utc, VERSION

def load(p): return json.loads(p.read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def now(): return dt.datetime.now(dt.timezone.utc)
def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"NCAAB research schedule adapter"}),timeout=40) as r:
        return json.load(r)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",type=pathlib.Path,required=True)
    p.add_argument("--output",type=pathlib.Path,required=True)
    p.add_argument("--date")
    args=p.parse_args()
    target=args.date or now().astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat()
    d=args.stage; m=load(d/"manifest.json"); hashes={"manifest.json":digest(d/"manifest.json")}
    def chunks(prefix,count):
        rows=[]
        for i in range(count):
            f=d/f"{prefix}_{i:03d}.json"; hashes[f.name]=digest(f); rows.extend(load(f))
        return rows
    boxes=chunks("team",m["chunks"]); finals=chunks("score",m["score_chunks"])
    observed=now()
    assert utc(m["retrieved_at"])<=observed
    assert len(boxes)==2*m["official_final_pairs"]
    assert len(finals)==m["scoreboard_finals"]
    assert not m.get("scoreboard_errors"),"staging scoreboard errors"
    assert m["scoreboard_through"]>=str(dt.date.fromisoformat(target)-dt.timedelta(days=1)), "stale staging"
    groups=defaultdict(list)
    for r in boxes: groups[r["game_id"]].append(r)
    bad={r["game"] for r in m.get("score_conflicts",[])}|{r["game"] for r in m.get("quarantined",[])}
    games=[]; excluded={}
    for s in finals:
        gid=s["game_id"]
        if s["date"]>=target: continue
        z=groups.get(gid,[])
        try:
            assert gid not in bad and len(z)==2
            h,a=sorted(z,key=lambda r:r["home_away"],reverse=True)
            assert h["home_away"]=="home" and a["home_away"]=="away"
            assert h["team_id"]==s["home_id"] and a["team_id"]==s["away_id"]
            assert h["opponent_id"]==a["team_id"] and a["opponent_id"]==h["team_id"]
            assert h["points"]==s["home_score"]==a["opp_points"] and a["points"]==s["away_score"]==h["opp_points"]
            assert type(s["neutral"]) is bool and h["neutral_site"]==a["neutral_site"]==s["neutral"]
            assert h["overtime_periods"]==a["overtime_periods"]==s["ot"]
            assert utc(s["tipoff_utc"])<observed and s["venue"]
            for r in (h,a):
                assert 2*r["fgm"]+r["three_pm"]+r["ftm"]==r["points"]
                assert all(r[k]>=0 for k in ("fga","orb","tov","fta"))
            poss=sum(r["fga"]-r["orb"]+r["tov"]+.475*r["fta"] for r in (h,a))/2
            assert poss>0
            pace=poss*40/(40+5*s["ot"])
            games.append(dict(game_id=gid,date=s["date"],tipoff_utc=s["tipoff_utc"],neutral=s["neutral"],game_possessions=poss,available_at=observed.isoformat(),home=dict(id=h["team_id"],points=h["points"],pace=pace),away=dict(id=a["team_id"],points=a["points"],pace=pace)))
        except (AssertionError,KeyError,TypeError,ValueError): excluded[str(gid)]="PAIR_OR_FINAL_QA"
    # Provider membership is provisional, not independently certified NCAA membership.
    root="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/"
    membership=fetch(root+"teams?groups=50&limit=500")
    league=membership["sports"][0]["leagues"][0]
    eligible={int(t["team"]["id"]) for t in league["teams"]}
    assert 350<=len(eligible)<=380,"provider D1 membership count outside expected range"
    # Schedule adapter explicitly projects only allowlisted fields; no market fields cross boundary.
    schedule=fetch(root+"scoreboard?groups=50&limit=500&dates="+target.replace("-",""))
    assert len(schedule["events"])<500
    targets=[]; statuses={}
    for e in schedule["events"]:
        c=e["competitions"][0]; teams={q["homeAway"]:q for q in c["competitors"]}
        gid=int(e["id"]); status=c.get("status",e.get("status",{})).get("type",{}).get("state")
        statuses[gid]=status
        targets.append(dict(game_id=gid,date=target,tipoff_utc=e["date"],neutral=c.get("neutralSite"),home_id=int(teams["home"]["team"]["id"]),away_id=int(teams["away"]["team"]["id"])))
    assert len({t["game_id"] for t in targets})==len(targets)
    cutoff=now(); rows=[]
    for t in sorted(targets,key=lambda t:t["tipoff_utc"]):
        gid=t["game_id"]
        if statuses[gid]!="pre" or utc(t["tipoff_utc"])<=now()+dt.timedelta(minutes=5):
            result={"status":"BLOCKED_STARTED_OR_NEAR_TIP"}
        elif type(t["neutral"]) is not bool:
            result={"status":"BLOCKED_UNKNOWN_VENUE"}
        else:
            result=score_target(games,eligible,t,cutoff,True)
        if utc(t["tipoff_utc"])<=now()+dt.timedelta(minutes=5):
            result={"status":"BLOCKED_NEAR_TIP_AT_COMPLETION"}
        rows.append(dict(target=t,**result))
    # Do not certify a row if the entire batch is too close to its tip.
    end=now()
    for row in rows:
        if "models" in row and utc(row["target"]["tipoff_utc"])<=end+dt.timedelta(minutes=5):
            row.pop("models"); row["status"]="BLOCKED_NEAR_TIP_AT_BATCH_END"
    report=dict(date=target,version=VERSION,cutoff_utc=cutoff.isoformat(),completed_utc=end.isoformat(),source_observed_utc=observed.isoformat(),source_manifest_timestamp=m["retrieved_at"],source_hashes=hashes,scorer_sha256=digest(pathlib.Path(__file__).with_name("ncaab_r082_shadow.py")),membership_ids=sorted(eligible),membership_status="PROVIDER_PROVISIONAL",historical_games=len(games),excluded=excluded,slate_count=len(targets),forecasted=sum("models" in r for r in rows),rows=rows,certification="RESEARCH_CANDIDATE_ONLY_NO_CHAMPION_PARITY_NO_MARKET_REVEAL")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f: json.dump(report,f,indent=2,allow_nan=False)
    assert load(args.output)==report
    print(json.dumps({k:report[k] for k in ("date","historical_games","slate_count","forecasted","certification")}))
if __name__=="__main__": main()
