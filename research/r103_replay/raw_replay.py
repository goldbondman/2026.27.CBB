"""Independent raw substitution replay pilot; no production weights."""
import pandas as pd, numpy as np, json, pathlib, re, unicodedata, collections,hashlib
P=pathlib.Path("r102_input");O=pathlib.Path("r103_replay");O.mkdir(exist_ok=True)
if not (P/"manifest.json").exists():P=P/"r102_output"
slots=[f"{s}_{i}" for s in ("home","away") for i in range(1,6)]
def norm(x):
    if pd.isna(x):return ""
    return "".join(c for c in unicodedata.normalize("NFKD",str(x)).casefold() if c.isalnum())
def key(x):return hashlib.sha256(("LRI-replay:"+str(x)).encode()).hexdigest()
def valid(x):return len(x)==5 and "" not in x
out=[];examples=[];counts=[]
for year in [2025,2026,2027]:
    a=pd.read_csv(P/f"audit_{year}.csv",dtype={"contest_id":str})
    games=sorted(a.loc[a.regulation.eq(True)&a.pbp_match.eq(True),"contest_id"].tolist(),key=key)[:150]
    e=pd.read_parquet(P/"raw"/f"ncaa_mbb_pbp_{year}.parquet",columns=["contest_id","period","clock","home","away","event_team","event_type","event_result","event_description","player_1","player_2"]+slots)
    e.contest_id=e.contest_id.astype(str);e=e[e.contest_id.isin(games)]
    sub=e.event_type.astype(str).str.contains("sub",case=False)|e.event_description.astype(str).str.contains(r"enters the game|leaves the game|checks in|checks out",case=False,regex=True)
    for r in e[sub].head(15).itertuples():examples.append(dict(season=year,event_type=r.event_type,result=r.event_result,description=r.event_description,p1=r.player_1,p2=r.player_2))
    for cid,g in e.groupby("contest_id",sort=False):
        bad=0;changes=0;unparsed=0;subn=0;compared=0;anchors=0;diff=0;no_anchor=0
        for period,d in g.groupby("period",sort=False):
            if period not in [1,2]:bad+=1;continue
            first=d.iloc[0];state=[set(norm(first[k]) for k in slots[:5]),set(norm(first[k]) for k in slots[5:])]
            if not all(valid(s) for s in state):no_anchor+=1;continue
            anchors+=1
            # First lineup is provider anchor, including second-half anchor: not independently certified.
            for ck,c in d.groupby((d.clock!=d.clock.shift()).cumsum(),sort=False):
                orig=[x.copy() for x in state];adds=[set(),set()];removes=[set(),set()]
                for r in c.itertuples():
                    typ=str(r.event_type).lower();res=str(r.event_result).lower();des=str(r.event_description).lower()
                    if not ("sub" in typ or re.search(r"enters the game|leaves the game|checks in|checks out",des)):continue
                    subn+=1;j=0 if r.event_team==r.home else 1 if r.event_team==r.away else -1
                    n=norm(r.player_1);n2=norm(r.player_2)
                    if j<0 or not n:unparsed+=1;continue
                    if n2 and (" for " in des or "replac" in des):
                        adds[j].add(n);removes[j].add(n2)
                    elif res in ("in","enter","entered","sub in","substitution in") or re.search(r"enters|checks in|sub(?:stitution)?[ _-]?in",typ+" "+des):
                        adds[j].add(n)
                    elif res in ("out","exit","exited","sub out","substitution out") or re.search(r"leaves|checks out|sub(?:stitution)?[ _-]?out",typ+" "+des):
                        removes[j].add(n)
                    else:unparsed+=1
                state=[(state[j]-removes[j])|adds[j] for j in range(2)]
                terminal=c.iloc[-1]
                target=[set(norm(terminal[k]) for k in slots[:5]),set(norm(terminal[k]) for k in slots[5:])]
                if not all(valid(s) for s in target):bad+=1;continue
                compared+=1;changes+=int(orig!=target)
                if state!=target:diff+=1
                if not all(valid(s) for s in state):bad+=1
                # Do not reset to provider at discrepancies: true replay must retain errors.
        out.append(dict(season=year,contest_id=cid,anchors=anchors,compared=compared,sub_events=subn,unparsed=unparsed,changes=changes,mismatches=diff,invalid=bad,missing_anchors=no_anchor,pass_replay=bool(anchors==2 and compared>0 and unparsed==0 and bad==0 and diff==0 and no_anchor==0)))
    z=[r for r in out if r["season"]==year]
    counts.append(dict(season=year,games=len(z),pass_replay=sum(x["pass_replay"] for x in z),sub_events=sum(x["sub_events"] for x in z),unparsed=sum(x["unparsed"] for x in z),clock_groups=sum(x["compared"] for x in z),mismatches=sum(x["mismatches"] for x in z)))
    print("REPLAY",json.dumps(counts[-1]),flush=True)
pd.DataFrame(out).to_csv(O/"raw_substitution_replay.csv",index=False)
pd.DataFrame(examples).to_csv(O/"substitution_examples.csv",index=False)
print("EXAMPLES",json.dumps(examples[:20],default=str),flush=True)
(O/"summary.json").write_text(json.dumps(counts,indent=2))
