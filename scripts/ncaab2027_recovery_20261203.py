#!/usr/bin/env python3
"""One-off pregame 2026-27 NCAA basketball source extraction.
Does not touch production data or credentials. Prints bounded, row-level NDJSON to job logs
and saves validation summaries in artifacts for cross-source reconciliation.
"""
import csv, hashlib, io, json, os, pathlib, sys, time
from datetime import datetime, timezone
import requests
import pyarrow.parquet as pq
import pandas as pd

OUT = pathlib.Path("source_staging_2027")
OUT.mkdir(exist_ok=True)
URLS = {
 "ESPN": "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_team_boxscores/team_box_2027.parquet",
 "NCAA": "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_team_box/ncaa_mbb_team_box_2027.parquet",
}
def report(kind, obj):
 print("NCAAB2027_"+kind+" "+json.dumps(obj,sort_keys=True,separators=(",",":"),default=str),flush=True)
def value(row, key, default=None):
 v=row.get(key,default)
 if v is None or pd.isna(v): return default
 if isinstance(v,(int,float,bool,str)): return v
 return str(v)
def integer(row,key,default=None):
 v=value(row,key)
 try: return int(v)
 except: return default
def get_data(name,url):
 r=requests.get(url,timeout=45,headers={"User-Agent":"ncaab-research-source-QA-2026-27"});r.raise_for_status()
 if len(r.content)<100 or r.content[:4]!=b"PAR1" or r.content[-4:]!=b"PAR1": raise RuntimeError(name+" corrupt Parquet header/footer")
 b=r.content
 t=pq.read_table(io.BytesIO(b))
 data=t.to_pandas()
 report("SOURCE",{"source":name,"url":url,"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest(),"rows":len(data),"cols":len(data.columns),"columns":list(data.columns),"as_of_utc":datetime.now(timezone.utc).isoformat()})
 data.to_parquet(OUT/(name.lower()+"_raw.parquet"))
 return data

es=get_data("ESPN",URLS["ESPN"])
nc=get_data("NCAA",URLS["NCAA"])
pairs={}
for rec in es.to_dict("records"):
 game=integer(rec,"game_id")
 team=integer(rec,"team_id")
 opp=integer(rec,"opponent_team_id")
 if game is None or team is None or opp is None: continue
 ha=str(value(rec,"team_home_away","")).lower()
 p={"game_id":game,"season":"2026-27","game_datetime":str(value(rec,"game_date_time",value(rec,"game_date",""))),
 "team_id":team,"team":str(value(rec,"team_display_name","")),"opponent_id":opp,
 "opponent":str(value(rec,"opponent_team_display_name","")),"home_away":ha,
 "points":integer(rec,"team_score"),"opp_points":integer(rec,"opponent_team_score"),
 "fgm":integer(rec,"field_goals_made"),"fga":integer(rec,"field_goals_attempted"),
 "three_pm":integer(rec,"three_point_field_goals_made"),"three_pa":integer(rec,"three_point_field_goals_attempted"),
 "ftm":integer(rec,"free_throws_made"),"fta":integer(rec,"free_throws_attempted"),
 "orb":integer(rec,"offensive_rebounds"),"drb":integer(rec,"defensive_rebounds"),
 "tov":integer(rec,"total_turnovers"),"ast":integer(rec,"assists"),
 "stl":integer(rec,"steals"),"blk":integer(rec,"blocks"),"pf":integer(rec,"fouls")}
 pairs.setdefault(game,[]).append(p)
valid=[];bad=[]
for game,ls in sorted(pairs.items()):
 reasons=[]
 if len(ls)!=2:reasons.append("PAIR_NOT_TWO")
 if len(ls)==2:
  a,b=ls
  if len({a["team_id"],b["team_id"]})!=2:reasons.append("DUP_TEAM")
  if {a["home_away"],b["home_away"]}!={"home","away"}:reasons.append("HOME_AWAY")
  if a["opponent_id"]!=b["team_id"] or b["opponent_id"]!=a["team_id"]:reasons.append("OPP_ID")
  if a["points"]!=b["opp_points"] or b["points"]!=a["opp_points"]:reasons.append("SCORE_MIRROR")
  for t in ls:
   keys=["points","fgm","fga","three_pm","three_pa","ftm","fta","orb","drb","tov"]
   if any(t[k] is None for k in keys):reasons.append("MISSING_BOX")
   elif not (t["fgm"]<=t["fga"] and t["three_pm"]<=t["fgm"] and t["three_pa"]<=t["fga"] and t["ftm"]<=t["fta"]):reasons.append("BOX_IMPOSSIBLE")
   elif 2*t["fgm"]+t["three_pm"]+t["ftm"]!=t["points"]:reasons.append("POINT_ARITHMETIC")
 if reasons:bad.append({"game":game,"reasons":sorted(set(reasons))})
 else:valid.extend(ls)

report("PAIR_SUMMARY",{"espn_source_rows":len(es),"espn_game_ids":len(pairs),"valid_pairs":len(valid)//2,"valid_team_rows":len(valid),"quarantined_game_ids":len(bad),"quarantined_examples":bad[:30],"ncaa_source_rows":len(nc),"ncaa_schema":list(nc.columns)})
with open(OUT/"valid_espn_2027.csv","w",newline="") as f:
 if valid:
  w=csv.DictWriter(f,fieldnames=list(valid[0]));w.writeheader();w.writerows(valid)
with open(OUT/"qa.json","w") as f:json.dump({"valid_games":len(valid)//2,"invalid_games":bad,"source_espn_rows":len(es),"source_ncaa_rows":len(nc)},f,indent=2)

# Second-source team-score and identity reconciliation. Keep ESPN and NCAA namespaces distinct.
ndf=nc.to_dict("records")
eidx={(v["game_id"],v["team_id"]):v for v in valid}
reconciled=[];unmatched=[];score_conflict=[];nc_seen=set()
for rec in ndf:
 gid=integer(rec,"espn_game_id");tid=integer(rec,"team_espn_team_id")
 if gid is None or tid is None:continue
 k=(gid,tid)
 if k in nc_seen:
  unmatched.append({"game":gid,"team":tid,"why":"NCAA_DUPLICATE"});continue
 nc_seen.add(k)
 row=eidx.get(k)
 pts=integer(rec,"pts");opp=integer(rec,"d_pts")
 if row is None:
  unmatched.append({"game":gid,"team":tid,"why":"NOT_IN_ESPN_VALIDATED"});continue
 if row["points"]!=pts or row["opp_points"]!=opp:
  score_conflict.append({"game":gid,"team":tid,"espn_pts":row["points"],"ncaa_pts":pts,"espn_opp":row["opp_points"],"ncaa_opp":opp});continue
 reconciled.append({"game_id":gid,"team_id":tid,"pts":pts,"opp_pts":opp,"home_espn_team_id":integer(rec,"home_espn_team_id"),"away_espn_team_id":integer(rec,"away_espn_team_id"),"ncaa_contest_id":integer(rec,"contest_id"),"ncaa_team_id":integer(rec,"team_ncaa_team_id")})

groups={}
for row in reconciled: groups.setdefault(row["game_id"],set()).add(row["team_id"])
full={gid for gid,teams in groups.items() if len(teams)==2}
report("CROSS_SOURCE",{"ncaa_rows":len(nc),"ncaa_with_valid_espn_match":len(reconciled),"cross_source_two_team_games":len(full),"cross_source_two_team_rows":2*len(full),"unmatched_ncaa":len(unmatched),"score_conflicts":len(score_conflict),"unmatched_examples":unmatched[:15],"conflict_examples":score_conflict[:15],"verified_game_ids":sorted(full)})
with open(OUT/"cross_source_match.csv","w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(reconciled[0]) if reconciled else ["game_id"]);w.writeheader();w.writerows(reconciled)

report("NCAA_DEBUG",{"sample_rows":nc.head(3)[["contest_id","espn_game_id","team_espn_team_id","home","away","team","pts","d_pts","team_ncaa_team_id"]].astype(str).to_dict("records"),"nonnull_espn_game_id":int(nc["espn_game_id"].notna().sum()),"nonnull_espn_team_id":int(nc["team_espn_team_id"].notna().sum()),"contest_id_dtype":str(nc["contest_id"].dtype),"espn_game_id_dtype":str(nc["espn_game_id"].dtype)})

# Pair NCAA records by native contest ID, then match ESPN via *both* ESPN team IDs and score identity.
# NCAA does not publish usable espn_game_id in this source version.
ngroups={}
for record in ndf:
 k=str(value(record,"contest_id",""))
 ngroups.setdefault(k,[]).append(record)
npairs=[];nbad=[]
for contest,records in ngroups.items():
 if len(records)!=2:
  nbad.append({"contest_id":contest,"reason":"NOT_TWO_ROWS"});continue
 home=str(value(records[0],"home",""));away=str(value(records[0],"away",""))
 nh=next((q for q in records if str(value(q,"team",""))==home),None)
 na=next((q for q in records if str(value(q,"team",""))==away),None)
 if nh is None or na is None:
  nbad.append({"contest_id":contest,"reason":"MISSING_HOME_AWAY_MATCH"});continue
 hp=integer(nh,"pts");ap=integer(na,"pts")
 if hp is None or ap is None or integer(nh,"d_pts")!=ap or integer(na,"d_pts")!=hp:
  nbad.append({"contest_id":contest,"reason":"SCORE_MIRROR"});continue
 h=integer(nh,"team_espn_team_id");a=integer(na,"team_espn_team_id")
 q={"contest_id":contest,"home":home,"away":away,"home_espn_id":h,"away_espn_id":a,"home_points":hp,"away_points":ap}
 npairs.append(q)
report("NCAA_PAIR_SUMMARY",{"games":len(npairs),"both_espn_ids":sum(1 for t in npairs if t["home_espn_id"] is not None and t["away_espn_id"] is not None),"missing_ids":sum(1 for t in npairs if t["home_espn_id"] is None or t["away_espn_id"] is None),"quarantine":nbad[:15],"total_ncaacontest_ids":len(ngroups)})

# Independent ESPN scoreboard status check for already completed source game dates.
# The date set comes from imported box rows; this does not request upcoming future Nov6 games.
status_index={}
dates=sorted({str(d)[:10].replace("-","") for d in es["game_date"].tolist() if str(d)[:4]=="2026"})
for day in dates:
 try:
  endpoint="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard"
  resp=requests.get(endpoint,params={"dates":day,"limit":500,"groups":50},timeout=25,headers={"User-Agent":"NCAABResearch2026QA/1.0"})
  resp.raise_for_status()
  events=resp.json().get("events",[])
  report("SCOREBOARD_BATCH",{"date":day,"events":len(events),"status_code":resp.status_code})
  for event in events:
   gid=int(event["id"]);comp=event.get("competitions",[])
   if not comp:continue
   first=comp[0];participants=first.get("competitors",[]);observed={}
   for t in participants:
    try:
     tid=int(t.get("team",{}).get("id"))
     observed[tid]={"points":int(t.get("score")),"homeAway":t.get("homeAway")}
    except Exception:pass
   stat=first.get("status",event.get("status",{}));period=stat.get("period")
   completed=stat.get("type",{}).get("completed")
   venue=first.get("venue",{})
   status_index[gid]={"game_id":gid,"date":day,"completed":completed,"period":period,"neutral_site":first.get("neutralSite"),"venue_id":venue.get("id"),"scoreboard":observed}
 except Exception as exc: report("SCOREBOARD_ERROR",{"date":day,"error":str(exc)[:200]})
official_valid=0;official_conflict=0
for gid,pair in pairs.items():
 s=status_index.get(gid)
 if s is None:continue
 good=(s["completed"] is True and len(pair)==2 and
       all(t["team_id"] in s["scoreboard"] and
           t["points"]==s["scoreboard"][t["team_id"]]["points"] and
           t["home_away"]==s["scoreboard"][t["team_id"]]["homeAway"] for t in pair))
 if good:official_valid+=1
 else:official_conflict+=1
 # report("OFFICIAL_STATUS",{"game_id":gid,"score_valid":good,"completed":s["completed"],"period":s["period"],"neutral_site":s["neutral_site"],"venue_id":s["venue_id"]})
report("OFFICIAL_SUMMARY",{"dates":dates,"events_found":len(status_index),"paired_game_ids":len(pairs),"official_espn_final_score_verified":official_valid,"official_conflict_or_incomplete":official_conflict,"no_scoreboard_event":len(pairs)-official_valid-official_conflict})


# Text chunks bridge binary source into connector; only public source data.
dest=pathlib.Path("data_recovery_20261203");dest.mkdir(exist_ok=True)
out=[]
for row in valid:
 s=status_index.get(row["game_id"])
 if not s or s["completed"] is not True or s["period"] is None or s["neutral_site"] is None: continue
 if row["team_id"] not in s["scoreboard"]:continue
 if row["points"]!=s["scoreboard"][row["team_id"]]["points"] or row["home_away"]!=s["scoreboard"][row["team_id"]]["homeAway"]:continue
 out.append(dict(row,neutral_site=s["neutral_site"],venue_id=s["venue_id"],overtime_periods=max(0,int(s["period"])-2),ncaa_dual_id=row["game_id"] in full))
groups={}
for row in out:groups.setdefault(row["game_id"],[]).append(row)
out=[r for pair in groups.values() if len(pair)==2 for r in pair]
for i in range(0,len(out),200):
 (dest/f"team_{i//200:03d}.json").write_text(json.dumps(out[i:i+200],separators=(",",":")))
manifest={"retrieved_at":datetime.now(timezone.utc).isoformat(),"espn_source_rows":len(es),"ncaa_source_rows":len(nc),"valid_arithmetic_pairs":len(valid)//2,"official_final_pairs":len(out)//2,"chunks":(len(out)+199)//200,"quarantined":bad,"score_conflicts":score_conflict,"urls":URLS}
(dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
report("EXPORT_MANIFEST",manifest)

# Scoreboard-only coverage through yesterday Pacific; retain only non-market fields.
from datetime import timedelta
from zoneinfo import ZoneInfo
start=datetime(2026,11,1).date()
end=datetime.now(ZoneInfo("America/Los_Angeles")).date()-timedelta(days=1)
scores=[];errors=[]
while start<=end:
 day=start.strftime("%Y%m%d")
 try:
  response=requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard",params={"dates":day,"limit":500,"groups":50},timeout=25)
  response.raise_for_status()
  ev=response.json().get("events",[])
  if len(ev)>=500:errors.append({"date":str(start),"error":"POSSIBLE_TRUNCATION"})
  for e in ev:
   c=e["competitions"][0];st=c.get("status",e.get("status",{}))
   if st.get("type",{}).get("completed") is not True:continue
   t={q["homeAway"]:q for q in c.get("competitors",[])}
   if set(t)!={"home","away"}:continue
   h,a=t["home"],t["away"]
   hp,ap=int(h["score"]),int(a["score"])
   if hp<=0 or ap<=0 or hp==ap:continue
   scores.append({"game_id":int(e["id"]),"date":str(start),"tipoff_utc":e.get("date"),"home_id":int(h["team"]["id"]),"away_id":int(a["team"]["id"]),"home":h["team"]["displayName"],"away":a["team"]["displayName"],"home_score":hp,"away_score":ap,"neutral":c.get("neutralSite"),"venue":c.get("venue",{}).get("id"),"ot":max(0,int(st.get("period",2))-2)})
 except Exception as exc:errors.append({"date":str(start),"error":str(exc)[:200]})
 start+=timedelta(days=1)
scores=sorted({q["game_id"]:q for q in scores}.values(),key=lambda q:(q["date"],q["game_id"]))
for i in range(0,len(scores),250):
 (dest/f"score_{i//250:03d}.json").write_text(json.dumps(scores[i:i+250],separators=(",",":")))
manifest.update({"scoreboard_finals":len(scores),"score_chunks":(len(scores)+249)//250,"scoreboard_errors":errors,"scoreboard_through":str(end)})
try:
 player_url="https://raw.githubusercontent.com/sportsdataverse/ncaa-mbb-hoops-data/main/mbb/player_box/parquet/ncaa_mbb_player_box_2027.parquet"
 pb=get_data("NCAA_PLAYER",player_url)
 manifest["player_source_rows"]=len(pb)
 manifest["player_columns"]=list(pb.columns)
 manifest["player_source_url"]=player_url
 for i in range(0,len(pb),300):
  (dest/f"player_{i//300:03d}.json").write_text(pb.iloc[i:i+300].to_json(orient="records",date_format="iso"))
 manifest["player_chunks"]=(len(pb)+299)//300
except Exception as exc:manifest["player_error"]=str(exc)[:500]
(dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
report("RECOVERY_EXTENSION",{"scoreboard_finals":len(scores),"errors":errors,"player_source_rows":manifest.get("player_source_rows"),"player_error":manifest.get("player_error")})

# Strict player identity and team-game completeness QA; no name-only imputation.
if "pb" in globals():
 from collections import defaultdict
 scoreboard={str(q["game_id"]):q for q in scores}
 def sid(v):
  if v is None or pd.isna(v):return None
  try:return str(int(float(v)))
  except:return str(v)
 accepted=[]; rejected=defaultdict(int); seen=set(); duplicates=set()
 for row in pb.to_dict("records"):
  game,team,player=map(sid,[row.get("espn_game_id"),row.get("team_espn_team_id"),row.get("player_id")])
  if None in (game,team,player):
   rejected["missing_strict_ids"]+=1;continue
  q=scoreboard.get(game)
  if q is None or team not in (str(q["home_id"]),str(q["away_id"])):
   rejected["unmatched_scoreboard_team"]+=1;continue
  key=(game,team,player)
  if key in seen:
   rejected["duplicate_player_game_team"]+=1;duplicates.add(key);continue
  seen.add(key)
  vals={k:value(row,k) for k in ["mins","pts","fgm","fga","tpm","tpa","ftm","fta","orb","drb","ast","stl","blk","tov","pf"]}
  if any(v is None for v in vals.values()):
   rejected["missing_stat"]+=1;continue
  if any(float(v)<0 for v in vals.values()) or vals["mins"]>40+5*q["ot"]+.05 or vals["fgm"]>vals["fga"] or vals["tpm"]>vals["tpa"] or vals["tpm"]>vals["fgm"] or vals["ftm"]>vals["fta"] or 2*vals["fgm"]+vals["tpm"]+vals["ftm"]!=vals["pts"]:
   rejected["stat_arithmetic_or_minutes"]+=1;continue
  accepted.append(dict(game_id=game,team_id=team,player_id=player,player=str(row.get("player","")),date=q["date"],**vals))
 accepted=[r for r in accepted if (r["game_id"],r["team_id"],r["player_id"]) not in duplicates]
 grouped=defaultdict(list)
 for row in accepted:grouped[(row["game_id"],row["team_id"])].append(row)
 complete=[]
 for (game,team),ls in grouped.items():
  q=scoreboard[game];target=q["home_score"] if team==str(q["home_id"]) else q["away_score"]
  if sum(r["pts"] for r in ls)==target and abs(sum(r["mins"] for r in ls)-(200+25*q["ot"]))<=2:
   complete.extend(ls)
 playerlogs=defaultdict(list)
 for row in complete:playerlogs[(row["team_id"],row["player_id"])].append(row)
 profile=[]
 for (team,player),ls in playerlogs.items():
  ls.sort(key=lambda r:r["date"])
  q={"team_id":team,"player_id":player,"player":ls[-1]["player"],"n":len(ls),"last_date":ls[-1]["date"]}
  for n in (3,5,7):
   tail=ls[-n:];q[f"l{n}_n"]=len(tail)
   for metric in ("mins","pts","fga","tpa","ast","tov"):
    q[f"l{n}_{metric}"]=round(sum(float(r[metric]) for r in tail)/len(tail),3)
  profile.append(q)
 for i in range(0,len(profile),250):
  (dest/f"player_profile_{i//250:03d}.json").write_text(json.dumps(profile[i:i+250],separators=(",",":")))
 pqreport={"raw":len(pb),"strict_rows":len(accepted),"rejection_counts":dict(rejected),"duplicate_keys":len(duplicates),"complete_team_games":len(set((r["game_id"],r["team_id"]) for r in complete)),"complete_game_player_rows":len(complete),"player_team_profiles":len(profile),"profile_chunks":(len(profile)+249)//250,"method":"strict ESPN game/team ID + NCAA player ID; source scoreboard score/OT; player score sum exact, minutes within 2 of 200+25*OT; no name-only joins; no D1 certification"}
 (dest/"player_qa.json").write_text(json.dumps(pqreport,indent=2))
 manifest["player_qa"]=pqreport
 (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
 report("PLAYER_QA",pqreport)
