"""Verify recovered archive integrity without evaluating the protected season."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import pyarrow.parquet as pq

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--champion",type=Path,required=True)
    p.add_argument("--daily",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with zipfile.ZipFile(a.champion) as z:
        m=json.loads(z.read("forecast_snapshot_manifest.json"))
        cfg=json.loads(z.read("forecast_freeze_config.json"))
        table=pq.read_table(io.BytesIO(z.read("frozen_candidate_predictions.parquet")),filters=[("season","<",2026)],columns=["game_id","season","mu_home","mu_away","pred_margin","pred_total","pwin_final","paway_final"]).to_pandas()
        if table.empty:raise ValueError("no eligible records")
        receipt={"source_commit":m["source_commit"],"config_digest_verified":hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()==m["config_sha256"],"archive_parquet_sha256":hashlib.sha256(z.read("frozen_candidate_predictions.parquet")).hexdigest(),"manifest_table_sha256":m["forecast_table_sha256"],"manifest_table_hash_reproduced":False,"manifest_hash_method":"not recovered","historical_rows":len(table),"manifest_rows":m["row_count"],"seasons":sorted(map(int,table.season.unique())),"unique_game_ids":int(table.game_id.nunique()),"margin_identity_max_error":float((table.mu_home-table.mu_away-table.pred_margin).abs().max()),"total_identity_max_error":float((table.mu_home+table.mu_away-table.pred_total).abs().max()),"win_probability_sum_max_error":float((table.pwin_final+table.paway_final-1).abs().max()),"exact_v14_rerun":False}
    with zipfile.ZipFile(a.daily) as z:
        lines=z.read("SHA256SUMS.txt").decode().splitlines()
        errs=[]
        for line in lines:
            h,n=line.split(maxsplit=1)
            n=n.lstrip("*").removeprefix("./")
            if n not in z.namelist() or hashlib.sha256(z.read(n)).hexdigest()!=h:errs.append(n)
        receipt.update({"dec18_freeze_files_checked":len(lines),"dec18_freeze_checksum_errors":errs,"new_daily_forecast_executed":False})
    with a.output.open("x") as out:
        json.dump(receipt,out,indent=2)
        out.write("\n")
if __name__=="__main__":main()
