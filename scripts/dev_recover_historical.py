"""DEV-01/02/14 recovery. Infrastructure audit, not a model-promotion experiment.
Only the explicitly unsealed historical 2024-25 season is loaded.
Historical source availability remains NULL unless actually supplied.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from cbb.governance.sealed import assert_unsealed

YEAR = 2025
LABEL = "2024-25"
BOX_STATS = ["points", "fgm", "fga", "three_pm", "three_pa", "ftm", "fta",
             "orb", "drb", "tov", "ast", "stl", "blk", "pf"]

def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--master",type=Path,required=True)
    p.add_argument("--branrank",type=Path,required=True)
    p.add_argument("--pbp",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    assert_unsealed([YEAR])
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    dbpath=out/"historical_staging.sqlite"
    require(not dbpath.exists(),"refusing to overwrite database")
    with a.master.open(encoding="utf-8-sig",newline="") as f:
        records=[r for r in csv.DictReader(f) if r["season"]==LABEL]
    teams=pd.DataFrame(records)
    require(len(teams)>0,"no eligible historical records")
    require(not teams.duplicated(["game_id","team_id"]).any(),"duplicate team game")
    for k in BOX_STATS:
        teams[k]=pd.to_numeric(teams[k],errors="raise")
        require(teams[k].notna().all() and (teams[k]>=0).all() and (teams[k]%1==0).all(),f"invalid {k}")
    require((teams.points==2*teams.fgm+teams.three_pm+teams.ftm).all(),"point identity")
    require((teams.fgm<=teams.fga).all() and (teams.three_pm<=teams.three_pa).all() and
            (teams.three_pm<=teams.fgm).all() and (teams.three_pa<=teams.fga).all() and
            ((teams.fgm-teams.three_pm)<=(teams.fga-teams.three_pa)).all() and
            (teams.ftm<=teams.fta).all(),"shooting identity")
    teams["tipoff_datetime"]=pd.to_datetime(teams.tipoff_datetime,utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    teams["date"]=teams.tipoff_datetime.str[:10]
    teams["season"]=YEAR
    teams["available_at"]=teams.available_at.replace("",None)
    teams["availability_certified"]=False
    teams["venue"]=teams.apply(lambda r:"neutral" if r.neutral_site=="TRUE" else ("home" if r.designated_home=="TRUE" else "away"),axis=1)
    for gid,g in teams.groupby("game_id",sort=False):
        require(len(g)==2,f"unpaired {gid}")
        x,y=g.to_dict("records")
        require(x["team_id"]==y["opponent_id"] and x["opponent_id"]==y["team_id"] and
                x["tipoff_datetime"]==y["tipoff_datetime"] and
                x["neutral_site"]==y["neutral_site"] and
                {x["designated_home"],y["designated_home"]}=={"TRUE","FALSE"} and
                x["game_status"]==y["game_status"]=="final",f"pair mismatch {gid}")
    teams["possessions"]=teams.fga-teams.orb+teams.tov+.44*teams.fta
    require((teams.possessions>0).all(),"nonpositive possession estimate")
    teams["ortg"]=100*teams.points/teams.possessions
    with zipfile.ZipFile(a.branrank) as z:
        cross=pd.DataFrame([r for r in csv.DictReader(io.TextIOWrapper(z.open("canonical_pbp_crosswalk.csv"))) if r["canonical_season"]==LABEL])
        cross=cross[cross.game_id.isin(teams.game_id)].copy()
        require(not cross.duplicated("contest_id").any() and not cross.duplicated("game_id").any(),"ambiguous crosswalk")
        cross["contest_id"]=cross.contest_id.astype(int)
        allowed=cross.contest_id.tolist()
        # Read only contest IDs independently linked to the eligible season.
        players=pq.read_table(io.BytesIO(z.read("boxes.parquet")),filters=[("id","in",allowed)]).to_pandas().reset_index(drop=True)
    cross["home_id_num"]=pd.to_numeric(cross.homeid,errors="raise").astype(int).astype(str)
    cross["away_id_num"]=pd.to_numeric(cross.awayid,errors="raise").astype(int).astype(str)
    # Exact game, team, date and score orientation check before attaching players.
    home=teams[teams.designated_home=="TRUE"].set_index("game_id")
    away=teams[teams.designated_home=="FALSE"].set_index("game_id")
    valid=[]
    mapping=[]
    for r in cross.itertuples():
        h=home.loc[r.game_id]; v=away.loc[r.game_id]
        ok=(h.date==r.utc_day and h.points==float(r.home_score) and
            v.points==float(r.away_score) and
            r.home_id_num!=r.away_id_num)
        valid.append(ok)
        if ok:
            mapping.extend([(r.home_id_num,h.team_id,r.game_id),(r.away_id_num,v.team_id,r.game_id)])
    cross["crosswalk_verified"]=valid
    mapping=pd.DataFrame(mapping,columns=["espn_team_id","team_id","game_id"])
    support=mapping.groupby(["espn_team_id","team_id"]).game_id.nunique().reset_index(name="games")
    # Two-source namespaces differ. Require a season-wide one-to-one mapping
    # with at least two independently matched games for each identity.
    support["unambiguous"]=(support.groupby("espn_team_id").team_id.transform("size")==1)&(support.groupby("team_id").espn_team_id.transform("size")==1)&(support.games>=2)
    identity=support[support.unambiguous][["espn_team_id","team_id"]]
    lookup=dict(zip(identity.espn_team_id,identity.team_id))
    cross["crosswalk_verified"]=cross.crosswalk_verified & cross.apply(lambda r:lookup.get(r.home_id_num)==home.loc[r.game_id].team_id and lookup.get(r.away_id_num)==away.loc[r.game_id].team_id,axis=1)
    accepted=cross[cross.crosswalk_verified].copy()
    players=players.merge(accepted[["contest_id","game_id"]],left_on="id",right_on="contest_id",how="inner",validate="many_to_one")
    players["espn_team_id"]=players.team.astype(int).astype(str)
    players=players.merge(identity,on="espn_team_id",how="inner",validate="many_to_one")
    players=players.merge(teams[["game_id","team_id","date","season"]],on=["game_id","team_id"],how="inner",validate="many_to_one")
    dup=players.duplicated(["game_id","team_id","player_id"],keep=False) | players.player_id.isna() | (players.player_id.astype(str).str.strip()=="")
    badgroups=players.loc[dup,["game_id","team_id"]].drop_duplicates().assign(duplicate_identity=True)
    players=players.merge(badgroups,on=["game_id","team_id"],how="left",validate="many_to_one")
    players["duplicate_identity"]=players.duplicate_identity.eq(True)
    # Point conservation is the minimum inclusion gate; other missing fields stay absent.
    sums=players.groupby(["game_id","team_id"]).agg(player_points=("pts","sum"),player_minutes=("mins","sum"),player_fga=("fga","sum"),player_fta=("fta","sum"),player_tov=("tov","sum"),player_rows=("player_id","size")).reset_index()
    audit=teams[["game_id","team_id","points","fga","fta","tov","overtime_periods"]].merge(sums,on=["game_id","team_id"],how="left",validate="one_to_one")
    audit["points_match"]=audit.points==audit.player_points
    audit["fga_match"]=audit.fga==audit.player_fga
    audit["fta_match"]=audit.fta==audit.player_fta
    audit["tov_match"]=audit.tov==audit.player_tov
    audit["expected_minutes"]=200+25*pd.to_numeric(audit.overtime_periods)
    audit["minutes_match"]=(audit.player_minutes-audit.expected_minutes).abs()<=.2
    audit=audit.merge(badgroups,on=["game_id","team_id"],how="left",validate="one_to_one")
    audit["status"]="missing"
    audit.loc[audit.player_rows.notna(),"status"]="rejected_stat_mismatch"
    audit.loc[audit.points_match & audit.fga_match & audit.fta_match & audit.minutes_match,"status"]="reconciled_partial_box"
    audit.loc[audit.duplicate_identity.eq(True),"status"]="rejected_duplicate_identity"
    players=players.merge(audit[["game_id","team_id","status"]],on=["game_id","team_id"],validate="many_to_one")
    players["available_at"]=None
    players["availability_certified"]=False
    players_ok=players[players.status=="reconciled_partial_box"].copy()
    # Additional comparison against the independently stored possession-reconstruction archive.
    with zipfile.ZipFile(a.pbp) as z:
        pbp=pq.read_table(io.BytesIO(z.read("pbp_cycle2/team_game_2025.parquet")),filters=[("season","==",YEAR)]).to_pandas()
    pbp["contest_id"]=pbp.contest_id.astype(int)
    pbp["espn_team_id"]=pbp.team_id.astype(str)
    pbp=pbp.drop(columns="team_id").merge(identity,on="espn_team_id",how="inner",validate="many_to_one")
    pbp=pbp.merge(accepted[["contest_id","game_id"]],on="contest_id",validate="many_to_one")
    pbp=pbp[~pbp.duplicated(["game_id","team_id"],keep=False)]
    pa=pbp[["game_id","team_id","pts","pace"]].merge(teams[["game_id","team_id","points"]],on=["game_id","team_id"],validate="one_to_one")
    pa["points_match"]=pa.pts==pa.points
    require(not teams.duplicated(["game_id","team_id"]).any(),"team key integrity")
    sources=[{"file":x.name,"sha256":digest(x)} for x in (a.master,a.branrank,a.pbp)]
    with sqlite3.connect(dbpath) as db:
        teams.to_sql("team_game_staging",db,index=False)
        cross.to_sql("crosswalk_audit",db,index=False)
        support.to_sql("team_identity_crosswalk",db,index=False)
        players_ok.to_sql("player_game_reconciled",db,index=False)
        players[players.status!="reconciled_partial_box"].to_sql("player_game_quarantine",db,index=False)
        audit.to_sql("player_reconciliation",db,index=False)
        pa.to_sql("pbp_reconciliation",db,index=False)
        pd.DataFrame(sources).to_sql("source_provenance",db,index=False)
        db.execute("CREATE UNIQUE INDEX team_game_key ON team_game_staging(game_id,team_id)")
        db.execute("CREATE UNIQUE INDEX player_game_key ON player_game_reconciled(game_id,team_id,player_id)")
        require(db.execute("PRAGMA integrity_check").fetchone()[0]=="ok","database corruption")
    teams[["date","game_id","team_id","opponent_id","ortg","possessions","season"]].to_csv(out/"r1_r2_replay_input.csv",index=False)
    summary={"season":LABEL,"team_rows":len(teams),"games":teams.game_id.nunique(),
             "teams":teams.team_id.nunique(),"unknown_availability_rows":int(teams.available_at.isna().sum()),
             "crosswalk_rows":len(cross),"crosswalk_verified":len(accepted),"team_identities_verified":len(identity),
             "player_rows_joined":len(players),"player_rows_reconciled":len(players_ok),
             "player_rows_quarantined":len(players)-len(players_ok),
             "player_team_game_status":audit.status.value_counts().to_dict(),
             "pbp_team_rows_matched":len(pa),"pbp_point_matches":int(pa.points_match.sum()),
             "source_files":sources,
             "pit_certified":False,"schedule_completeness_certified":False,
             "player_box_complete":False,"sealed_2026_used":False}
    (out/"intake_receipt.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
