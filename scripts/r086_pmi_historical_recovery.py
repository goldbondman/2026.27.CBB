import hashlib, json, pathlib, datetime, io
import pandas as pd
import requests
ROOT=pathlib.Path("data_recovery_r086");ROOT.mkdir(exist_ok=True)
SOURCE="https://raw.githubusercontent.com/sportsdataverse/ncaa-mbb-hoops-data/main/mbb"
FIELDS="espn_game_id team_espn_team_id player_id clean_name mins pts fga tpa rima mida pbacka fga_trans pts_trans pts_half fta tov ast o_poss rimm midm tpm fgm pts_unast ftm orb drb blk stl rima_trans tpa_trans fgm_ast rimm_ast tpm_ast pf game_date contest_id team_ncaa_team_id home_espn_team_id away_espn_team_id season".split()
manifest={"retrieved_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"datasets":[],"market_inputs":False,"eligibility":"raw historical source staging only; not certified point-in-time or D1"}
for dataset, years in [("player_box",[2025,2026]),("rosters",[2025,2026,2027]),("team_rosters",[2025,2026,2027])]:
 for year in years:
  filename=f"ncaa_mbb_{dataset}_{year}.parquet"
  url=f"{SOURCE}/{dataset}/parquet/{filename}"
  r=requests.get(url,timeout=120);r.raise_for_status()
  assert r.content[:4]==b"PAR1",url
  df=pd.read_parquet(io.BytesIO(r.content))
  (ROOT/filename).write_bytes(r.content)
  if dataset=="player_box":
   keep=[c for c in FIELDS if c in df.columns]
   required={"espn_game_id","team_espn_team_id","player_id","mins","pts","fga","tpa","rima","mida","fta"}
   missing=sorted(required-set(keep))
  else:
   # Preserve only columns relevant to identifying players, team, position, and physical profile in readable export.
   keep=[c for c in df.columns if any(k in str(c).lower() for k in ["player","name","team","position","height","weight","season","school","class","year","jersey","number","id"]) and not any(k in str(c).lower() for k in ["birth","email","address","phone","hometown"])]
   missing=[]
  entry={"dataset":dataset,"season":year,"url":url,"sha256":hashlib.sha256(r.content).hexdigest(),"bytes":len(r.content),"rows":len(df),"columns":list(df.columns),"json_fields":keep,"required_missing":missing,"parts":[]}
  for i in range(0,len(df),700):
   part=df.iloc[i:i+700][keep]
   name=f"{dataset}_{year}_{i//700:04d}.json"
   content=part.to_json(orient="values",date_format="iso",double_precision=10)
   (ROOT/name).write_text(content)
   entry["parts"].append({"file":name,"rows":len(part),"sha256":hashlib.sha256(content.encode()).hexdigest()})
  if dataset!="player_box":
   entry["position_columns"]=[c for c in keep if "position" in c.lower()]
   entry["position_nonnull"]={c:int(df[c].notna().sum()) for c in entry["position_columns"]}
  manifest["datasets"].append(entry)
  print(dataset,year,len(df),keep,missing,flush=True)
(ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
