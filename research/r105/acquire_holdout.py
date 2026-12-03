"""Frozen 300-game acquisition cohort, without outcome-dependent replacement."""
import pathlib,json,gzip,hashlib,concurrent.futures,requests,pandas as pd,os
P=pathlib.Path("r102_input");O=pathlib.Path("r105_holdout");O.mkdir(exist_ok=True);(O/"sources").mkdir(exist_ok=True)
if not (P/"manifest.json").exists():P=P/"r102_output"
def h(x):return hashlib.sha256(x).hexdigest()
def one(item):
 y,c,gid,ht,at,hp,ap=item;r=dict(season=y,contest_id=c,espn_game_id=gid,home_id=ht,away_id=at,expected_h=hp,expected_a=ap)
 try:
  url=f"https://raw.githubusercontent.com/sportsdataverse/ncaa-mbb-hoops-raw/main/mbb/raw/{y}/{c}.json.gz"
  q=requests.get(url,timeout=(10,30));q.raise_for_status();b=q.content;v=json.loads(gzip.decompress(b))
  if str(v.get("contest_id"))!=c:raise ValueError("NCAA contest ID mismatch")
  (O/"sources"/f"{y}_{c}_ncaa.json.gz").write_bytes(b);r.update(ncaa_sha=h(b),ncaa_bytes=len(b),ncaa_capture=v.get("captured_at"))
 except Exception as e:r["ncaa_error"]=str(e)
 try:
  q=requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary",params={"event":gid},timeout=(10,30));q.raise_for_status();v=q.json()
  cs=v["header"]["competitions"][0]["competitors"];sc={str(a["id"]):int(a["score"]) for a in cs}
  # Only permit game-play, roster, box-minute and score fields. No market/WP.
  plays=[{k:p[k] for k in ["id","type","text","period","clock","team","participants","homeScore","awayScore","scoringPlay","sequenceNumber"] if k in p} for p in v.get("plays",[])]
  box={"players":v.get("boxscore",{}).get("players",[])}
  z={"plays":plays,"boxscore":box,"header":{"competitions":[{"competitors":[{k:x[k] for k in ["id","score","homeAway"] if k in x} for x in cs]}]}}
  b=json.dumps(z,separators=(",",":")).encode();(O/"sources"/f"{y}_{c}_espn.json.gz").write_bytes(gzip.compress(b,mtime=0))
  r.update(espn_sha=h(b),espn_plays=len(plays),score_match=sc.get(ht)==hp and sc.get(at)==ap)
 except Exception as e:r["espn_error"]=str(e)
 return r
allrows=[]
for y in (2025,2026,2027):
 a=pd.read_csv(P/f"audit_{y}.csv",dtype={"contest_id":str});a=a[a.regulation.eq(True)&a.pbp_match.eq(True)].set_index("contest_id")
 m=pd.read_parquet(P/"raw"/f"ncaa_mbb_pbp_{y}.parquet",columns=["contest_id","espn_game_id","home_espn_team_id","away_espn_team_id"]).dropna().drop_duplicates()
 m.contest_id=m.contest_id.astype(str);m=m[~m.contest_id.duplicated(False)].set_index("contest_id")
 # Exclude every intended R104 pilot and R103 raw replay game, plus R103 independent sample if supplied.
 exclude=set(sorted(a.index,key=lambda x:h(("R104:"+x).encode()))[:16])|set(sorted(a.index,key=lambda x:h(("LRI-replay:"+x).encode()))[:150])
 for f in pathlib.Path("r103_input").rglob("independent.csv"):
  old=pd.read_csv(f,dtype={"contest_id":str});exclude.update(old.loc[old.season.eq(y),"contest_id"])
 pool=sorted(set(a.index)&set(m.index)-exclude,key=lambda x:h(("R105-HOLDOUT-FROZEN:"+x).encode()))
 chosen=pool[:100];items=[]
 for c in chosen:
  g,ht,at=[str(int(x)) for x in m.loc[c].tolist()]
  items.append((y,c,g,ht,at,int(a.loc[c,"home_score"]),int(a.loc[c,"away_score"])))
 (O/f"selection_{y}.json").write_text(json.dumps(items))
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:rr=list(ex.map(one,items))
 allrows.extend(rr)
 print("ACQUIRE",json.dumps(dict(season=y,selected=len(items),ncaa=sum("ncaa_sha" in r for r in rr),espn=sum("espn_sha" in r for r in rr),both=sum("ncaa_sha" in r and "espn_sha" in r for r in rr),score_match=sum(r.get("score_match",False) for r in rr))),flush=True)
 (O/"results.json").write_text(json.dumps(allrows,indent=2,default=str))
