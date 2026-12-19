"""Render the actual frozen scores; no odds, post-tip recalculation or substitutions."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,json
from grade_daily import collect
def load(p):return json.loads(p.read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument("--r082",type=Path,required=True);p.add_argument("--rcd",type=Path);p.add_argument("--stage",type=Path,required=True);p.add_argument("--settlement",type=Path);a=p.parse_args()
    b=load(a.r082);r=load(a.rcd) if a.rcd and a.rcd.exists() else None
    if r:assert r["date"]==b["date"] and r["status"]=="RESEARCH_SHADOW_NOT_CHAMPION"
    z={x["game_id"]:x for x in (r["rows"] if r else [])}
    # When the runner is retried, do not hide original eligible forecasts just because
    # current run occurred after tipoff. Use the same earliest-freeze rule as grading.
    historical,_=collect(a.r082.parent)
    first={(q["game_id"],q["model"]):q for q in historical if q["date"]==b["date"]}
    def first_score(gid,model):
        x=first.get((gid,model))
        return fmt(x["home_score"],x["away_score"]) if x else None
    names={}
    for f in sorted(a.stage.glob("team_*.json")):
        for t in load(f):names[t["team_id"]]=t["team"];names[t["opponent_id"]]=t["opponent"]
    def label(t):return names.get(t,str(t)).replace("|","/")
    def fmt(h,v):return f"{v:.1f}–{h:.1f} ({h-v:+.1f}; {h+v:.1f})"
    print(f"## {b['date']} Market-blind forecast report")
    print(f"- R082 frozen: {b['completed_utc']}; {b['forecasted']}/{b['slate_count']} games")
    print(f"- RCD fixed-weight shadow: {r['forecasted']} games; frozen {r['completed_utc']}" if r else "- RCD unavailable in this run; only prior valid same-day freezes may be carried forward.")
    print("- Columns: away–home score (designated home margin; total). No market data. Research shadows only.")
    if first:
        print("- Day-to-date columns use first valid pretip freeze for each model/game, including prior same-day runs.")
        print("- Day-to-date counts: "+", ".join(f"{k}: {sum(m==k for _,m in first)}" for k in ("R082_D1_FULL","R082_REC8_PATH_DIRECT","RCD_NETWORK","RCD_COMBINED")))
    print("| PT | Matchup | D1 Full | Recursive Path | RCD Network | RCD Combined | Network + tempo | 50/50 blend | 90+ probability away / home (score model) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in b["rows"]:
        t=row["target"];gid=t["game_id"];tip=datetime.fromisoformat(t["tipoff_utc"].replace("Z","+00:00")).astimezone(ZoneInfo("America/Los_Angeles")).strftime("%H:%M")
        if "models" in row:
            q=row["models"];d=q["R082_D1_FULL"];c=q["R082_REC8_PATH_DIRECT"];db=fmt(d["home_score"],d["away_score"]);cb=fmt(c["home_score"],c["away_score"])
        else:db=row["status"];cb="—"
        n=z.get(gid);rb=[fmt(n[k+"_home"],n[k+"_away"]) if n else "—" for k in ("RCD_NETWORK","RCD_COMBINED")]
        db=first_score(gid,"R082_D1_FULL") or db; cb=first_score(gid,"R082_REC8_PATH_DIRECT") or cb
        rb=[first_score(gid,k) or v for k,v in zip(("RCD_NETWORK","RCD_COMBINED"),rb)]
        risk=first.get((gid,"RCD_NETWORK"),{})
        pr=" / ".join(f"{risk['p90_score_'+side]:.1%}" for side in ("away","home")) if "p90_score_home" in risk else "—"
        tempo=first_score(gid,"HYBRID_TEMPO_V1") or "—"
        blend=first_score(gid,"HYBRID_BLEND_V1") or "—"
        print(f"| {tip} | {label(t['away_id'])} {'vs.' if t['neutral'] else '@'} {label(t['home_id'])} | {db} | {cb} | {rb[0]} | {rb[1]} | {tempo} | {blend} | {pr} |")
    if a.settlement and a.settlement.exists():
        s=load(a.settlement);print(f"\n### Independent settlement through {s['scoreboard_through']}")
        print("| Model | Graded | Pending | Winner % | Margin MAE | Total MAE |");print("|---|---:|---:|---:|---:|---:|")
        for q in s["scorecards"]:
            w=f"{q['winner_accuracy']:.1%}" if "winner_accuracy" in q else "—";m=f"{q['margin_mae']:.2f}" if "margin_mae" in q else "—";tt=f"{q['total_mae']:.2f}" if "total_mae" in q else "—"
            print(f"| {q['model']} | {q['settled']} | {q['pending']} | {w} | {m} | {tt} |")
        print(f"\nMatched settled D1 Full / RCD Network / RCD Combined games: {s['matched_games']}.")
if __name__=="__main__":main()
