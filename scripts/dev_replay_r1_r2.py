"""Run unchanged repository recursive O/D implementation on an eligible staging input.
This is a deterministic execution check, not exact champion replication or PIT certification.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from cbb.ratings.recursive import RecursiveOD
from cbb.governance.sealed import assert_unsealed

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    frame=pd.read_csv(a.input,dtype={"game_id":str,"team_id":str,"opponent_id":str})
    assert_unsealed(frame.season.unique())
    a.output.mkdir(parents=True,exist_ok=False)
    res=RecursiveOD(base_k=.12,maturity_amplitude=.20,maturity_horizon=10,multiplier_min=.5,multiplier_max=1.5).run(frame)
    res.to_csv(a.output/"predictions.csv",index=False,float_format="%.12g")
    receipt={"model":"repository frozen_r1_r2 recursive O/D core",
             "scope":"single-season initialization at default state, no original historical priors",
             "rows":len(res),"games":res.game_id.nunique(),"ortg_mae":float((res.prediction-res.actual).abs().mean()),
             "input_sha256":hashlib.sha256(a.input.read_bytes()).hexdigest(),
             "prediction_sha256":hashlib.sha256((a.output/"predictions.csv").read_bytes()).hexdigest(),
             "sealed_2026_used":False,"production_certified":False,"point_in_time_certified":False}
    (a.output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt)
if __name__=="__main__":main()
