"""R104 dual-source lineup pilot. Frozen sample, no market fields or production writes."""
import pandas as pd,numpy as np,requests,pathlib,json,gzip,hashlib,re,unicodedata,collections,concurrent.futures
from bs4 import BeautifulSoup
P=pathlib.Path("r102_input");O=pathlib.Path("r104_output");O.mkdir(exist_ok=True)
if not (P/"manifest.json").exists():P=P/"r102_output"
RAW=O/"sources";RAW.mkdir(exist_ok=True)
def norm(x):return "".join(c for c in unicodedata.normalize("NFKD",str(x)).casefold() if c.isalnum())
def ck(x):
    m=re.fullmatch(r"(\d{1,2}):(\d{2}(?:\.\d+)?)",str(x).strip())
    return int(m[1])*60+float(m[2]) if m else None
def h(x):return hashlib.sha256(x).hexdigest()
def strings(x,path=""):
    if isinstance(x,dict):
        for k,v in x.items():yield from strings(v,path+"/"+str(k))
    elif isinstance(x,list):
        for i,v in enumerate(x):yield from strings(v,path+"/"+str(i))
    elif isinstance(x,str) and ("<table" in x.lower() or "<html" in x.lower()):yield path,x
def direction(t):
    t=t.lower()
    if re.search(r"substitution\s*in|sub\s+in|enters the game|checks in|enters game",t):return "IN"
    if re.search(r"substitution\s*out|sub\s+out|leaves the game|checks out|exits the game|leaves game",t):return "OUT"
    return None
def matchnames(text,alias):
    s=norm(text);cand=[(len(k),v,k) for k,v in alias.items() if len(k)>=5 and k in s]
    if not cand:return []
    cand.sort(reverse=True)
    # remove shorter overlapping spelling variants of the same name and ambiguous substrings
    res=[]
    for _,v,k in cand:
        if v not in res and not any(k in kk and vv!=v for _,vv,kk in cand if len(kk)>len(k)):res.append(v)
    return res
def log(tag,x):print(tag,json.dumps(x,default=str),flush=True)
def espn_box(o,teams):
    ro={};starts={};mins={};alias={}
    for t in o.get("boxscore",{}).get("players",[]):
        tid=str(t["team"]["id"])
        if tid not in teams:continue
        ro[tid]={};starts[tid]=set()
        for s in t["statistics"]:
            if "MIN" not in s.get("labels",[]):continue
            k=s["labels"].index("MIN")
            for p in s.get("athletes",[]):
                a=p["athlete"];pid=str(a["id"]);nm=a["displayName"];v=p.get("stats",[])
                if len(v)<=k or v[k] in ("--","",None):continue
                m=ck(v[k]);m=m/60 if m is not None else float(v[k])
                ro[tid][pid]=nm;mins[pid]=m
                if p.get("starter"):starts[tid].add(pid)
                for z in [nm,a.get("shortName",""),a.get("fullName","")]:
                    if z:alias.setdefault(norm(z),set()).add(pid)
    return ro,starts,mins,{k:next(iter(v)) for k,v in alias.items() if len(v)==1}
def espn_events(o,alias,ro):
    rows=[];unparsed=[];kinds=collections.Counter()
    for i,p in enumerate(o.get("plays",[])):
        typ=p.get("type",{}).get("text","");txt=p.get("text","");period=p.get("period",{}).get("number");c=ck(p.get("clock",{}).get("displayValue"));tid=str(p.get("team",{}).get("id",""))
        kinds[typ]+=1
        if not ("substitut" in typ.lower() or direction(txt) or " enters the game for " in txt.lower()):continue
        if period not in (1,2) or c is None:continue
        # Explicit textual names, no guessing participant direction.
        parts=re.split(r"\s+enters the game for\s+",txt,flags=re.I)
        if len(parts)==2:
            a=matchnames(parts[0],alias);b=matchnames(parts[1],alias)
            pairs=[("IN",a),("OUT",b)]
        else:
            d=direction(typ+" "+txt);pairs=[(d,matchnames(txt,alias))]
        for d,pp in pairs:
            if len(pp)!=1 or not d:
                unparsed.append([period,c,typ,txt]);continue
            pid=pp[0];tt=[t for t,z in ro.items() if pid in z]
            if len(tt)!=1 or (tid in ro and tid!=tt[0]):unparsed.append([period,c,typ,txt]);continue
            rows.append((period,c,tt[0],d,pid))
    return rows,unparsed,kinds
def ncaa_events(bundle,alias,ro):
    candidates=[];examples=[]
    for path,html in strings(bundle):
        soup=BeautifulSoup(html,"lxml")
        for ti,tab in enumerate(soup.find_all("table")):
            trows=tab.find_all("tr")
            if not any(direction(tr.get_text(" ",strip=True)) for tr in trows):continue
            parsed=[];bad=[];period=None;last=None;resets=0
            # Use table context only if explicitly labeled; otherwise detect reset from countdown.
            cap=tab.find("caption");context=cap.get_text(" ",strip=True) if cap else ""
            heading=tab.find_previous(["h1","h2","h3","h4"]);context+=" "+(heading.get_text(" ",strip=True) if heading else "")
            if re.search(r"second half|2nd half|half 2",context,re.I):period=2
            elif re.search(r"first half|1st half|half 1",context,re.I):period=1
            for tr in trows:
                cells=[x.get_text(" ",strip=True) for x in tr.find_all(["td","th"],recursive=False)]
                if not cells:continue
                tt=" ".join(cells)
                if re.search(r"second half|2nd half|half 2",tt,re.I) and not direction(tt):period=2;last=None
                elif re.search(r"first half|1st half|half 1",tt,re.I) and not direction(tt):period=1;last=None
                times=[ck(x) for x in cells if ck(x) is not None]
                if times:
                    c=times[0]
                    if last is not None and c>last+60:period=(period or 1)+1;resets+=1
                    last=c
                else:c=last
                for cell in cells:
                    d=direction(cell)
                    if not d:continue
                    pp=matchnames(cell,alias)
                    if len(examples)<10:examples.append([path,ti,period,c,cell,pp])
                    if len(pp)!=1 or c is None:bad.append([period,c,cell]);continue
                    pid=pp[0];ts=[t for t,z in ro.items() if pid in z]
                    if len(ts)!=1:bad.append([period,c,cell]);continue
                    parsed.append((period,c,ts[0],d,pid))
            candidates.append(dict(path=path,table=ti,period=period,rows=parsed,bad=bad,context=context,resets=resets))
    # Separate half tables may have no headings; use order only if exactly two unlabeled tables from same page.
    by=collections.defaultdict(list)
    for x in candidates:by[x["path"]].append(x)
    best=[]
    for path,cs in by.items():
        rr=[];bb=[]
        if len(cs)==2 and all(all(r[0] is None for r in x["rows"]) for x in cs):
            for i,x in enumerate(cs,1):rr.extend([(i,*r[1:]) for r in x["rows"]]);bb.extend(x["bad"])
        else:
            for x in cs:rr.extend(x["rows"]);bb.extend(x["bad"])
        best.append((rr,bb,path))
    if not best:return [],[],examples,[]
    rr,bb,path=max(best,key=lambda z:len(z[0]))
    return rr,bb,examples,[dict(path=x["path"],table=x["table"],n=len(x["rows"]),bad=len(x["bad"]),context=x["context"],resets=x["resets"]) for x in candidates]
def reconcile(a,b):
    aa=collections.Counter(a);bb=collections.Counter(b);exact=sum((aa&bb).values())
    # tolerance match same player/team/direction/period within one second, one-to-one.
    rest=list((bb-aa).elements());tol=0
    for r in (aa-bb).elements():
        for i,s in enumerate(rest):
            if r[0]==s[0] and r[2:]==s[2:] and abs(r[1]-s[1])<=1:
                tol+=1;rest.pop(i);break
    return exact,tol,len(a)-exact-tol,len(b)-exact-tol
def replay(events,starts,half2,mins,teams):
    state={t:set(starts.get(t,[])) for t in teams};dur=collections.Counter();errors=[];intervals=[];half1_end=None
    for p in (1,2):
        if p==2:
            half1_end={t:sorted(z) for t,z in state.items()}
            state={t:set(half2.get(t,[])) for t in teams}
        if any(len(z)!=5 for z in state.values()):errors.append("bad anchor "+str(p));break
        groups=collections.defaultdict(list)
        for r in events:
            if r[0]==p:groups[r[1]].append(r)
        prev=1200
        for c,rs in sorted(groups.items(),reverse=True):
            if c>prev or c<0:errors.append("clock");continue
            for t,z in state.items():
                for pid in z:dur[pid]+=(prev-c)/60
            if prev>c:intervals.append([p,prev,c,{t:sorted(z) for t,z in state.items()}])
            for t in teams:
                add={r[4] for r in rs if r[2]==t and r[3]=="IN"};rem={r[4] for r in rs if r[2]==t and r[3]=="OUT"}
                # same-clock in/out net cancellation is ambiguous: do not count it as a verified transition.
                if add&rem:errors.append("same clock repeat")
                if not rem<=state[t] or add&state[t]:errors.append("membership")
                state[t]=(state[t]-rem)|add
                if len(state[t])!=5:errors.append("five")
            prev=c
        for t,z in state.items():
            for pid in z:dur[pid]+=prev/60
        if prev>0:intervals.append([p,prev,0,{t:sorted(z) for t,z in state.items()}])
    positive={p for p,v in mins.items() if v>0};observed={p for p,v in dur.items() if v>1e-8};errs=[abs(dur.get(p,0)-v) for p,v in mins.items() if v>0 or dur.get(p,0)>0]
    return dict(errors=len(errors),error_types=dict(collections.Counter(errors)),seconds=sum(z[1]-z[2] for z in intervals),minute_mae=float(np.mean(errs)) if errs else None,max_min_error=max(errs) if errs else None,missing=len(positive^observed),pass_minutes=bool(errs and not errors and positive==observed and max(errs)<=1.01 and sum(z[1]-z[2] for z in intervals)==2400),half1_end=half1_end),intervals
def one(item):
    y,cid,gid,ht,at,hp,ap,anchor,alias_nc=item;teams=[ht,at];res=dict(season=y,contest_id=cid,espn_game_id=gid)
    try:
        u=f"https://raw.githubusercontent.com/sportsdataverse/ncaa-mbb-hoops-raw/main/mbb/raw/{y}/{cid}.json.gz"
        r=requests.get(u,timeout=(10,35));r.raise_for_status();raw=r.content;bundle=json.loads(gzip.decompress(raw));(RAW/f"{y}_{cid}_ncaa.json.gz").write_bytes(raw)
        res.update(ncaa_bytes=len(raw),ncaa_sha=h(raw),bundle_keys=list(bundle) if isinstance(bundle,dict) else [],html_paths=[k for k,v in strings(bundle)])
        e=requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary",params={"event":gid},timeout=(10,35));e.raise_for_status();o=e.json()
        # Retain only box, plays and competitor scores; exclude odds/pickcenter and WP.
        plays=[{k:p[k] for k in ["id","type","text","period","clock","team","participants","homeScore","awayScore","scoringPlay"] if k in p} for p in o.get("plays",[])]
        o2={"plays":plays,"boxscore":{"players":o.get("boxscore",{}).get("players",[])},"header":{"competitions":[{"competitors":[{k:c[k] for k in ["id","score","homeAway"] if k in c} for c in o["header"]["competitions"][0]["competitors"]]}]}}
        b=json.dumps(o2,separators=(",",":")).encode();(RAW/f"{y}_{cid}_espn.json.gz").write_bytes(gzip.compress(b));res.update(espn_bytes=len(b),espn_sha=h(b),espn_plays=len(plays))
        scores={str(x["id"]):int(x["score"]) for x in o2["header"]["competitions"][0]["competitors"]};res["score_match"]=scores.get(ht)==hp and scores.get(at)==ap
        ro,starts,mins,alias=espn_box(o2,teams)
        # NCAA clean name + original token aliases map only exact same-game normalized name.
        cross=[]
        for nc,token,clean in alias_nc:
            pid=alias.get(norm(clean))
            if pid:
                cross.append([nc,pid,clean]);k=norm(token)
                if k not in alias or alias[k]==pid:alias[k]=pid
        anchors={p:{t:{alias.get(norm(n),"") for n in names} for t,names in aa.items()} for p,aa in anchor.items()}
        res["starter_match"]=all(anchors.get(1,{}).get(t,set())==starts.get(t,set()) and len(starts.get(t,set()))==5 for t in teams)
        res["half2_anchor_complete"]=all(len(anchors.get(2,{}).get(t,set()))==5 and "" not in anchors[2][t] for t in teams)
        ee,eb,types=espn_events(o2,alias,ro);nn,nb,ex,meta=ncaa_events(bundle,alias,ro)
        res.update(espn_sub=len(ee),ncaa_sub=len(nn),espn_unparsed=len(eb),ncaa_unparsed=len(nb),ncaa_tables=meta,examples=ex[:3],espn_bad_examples=eb[:3],espn_types=dict(types),crosswalk=len(cross))
        exa,tol,na,ea=reconcile(nn,ee);res.update(exact=exa,tol1=tol,ncaa_only=na,espn_only=ea)
        if res["half2_anchor_complete"]:
            for label,events in [("ESPN",ee),("NCAA",nn)]:
                z,it=replay(events,starts,anchors[2],mins,teams)
                res[label]=z
                if z["pass_minutes"] and res["score_match"]:
                    (O/f"{y}_{cid}_{label}_intervals.json").write_text(json.dumps(it))
        (O/f"{y}_{cid}_events.json").write_text(json.dumps(dict(ncaa=nn,espn=ee,ncaa_unparsed=nb,espn_unparsed=eb,crosswalk=cross),default=str))
        res["dual_candidate"]=bool(res["score_match"] and res["starter_match"] and len(nn)>0 and na==0 and ea==0 and not nb and not eb and res.get("ESPN",{}).get("pass_minutes") and res.get("NCAA",{}).get("pass_minutes"))
    except Exception as e:res["error"]=str(e)
    return res
allres=[]
for y in [2025,2026,2027]:
    a=pd.read_csv(P/f"audit_{y}.csv",dtype={"contest_id":str});a=a[a.regulation.eq(True)&a.pbp_match.eq(True)].set_index("contest_id")
    sl=[f"{s}_{i}" for s in ["home","away"] for i in range(1,6)]
    e=pd.read_parquet(P/"raw"/f"ncaa_mbb_pbp_{y}.parquet",columns=["contest_id","period","espn_game_id","home_espn_team_id","away_espn_team_id"]+sl+[k+"_player_id" for k in sl]+[k+"_clean_name" for k in sl])
    e.contest_id=e.contest_id.astype(str)
    # Hash sample 16 per season before looking at lineups or event outcomes.
    chosen=sorted(a.index,key=lambda x:h(("R104:"+x).encode()))[:16];items=[]
    for cid,g in e[e.contest_id.isin(chosen)].groupby("contest_id",sort=False):
        m=g[["espn_game_id","home_espn_team_id","away_espn_team_id"]].dropna().drop_duplicates()
        if len(m)!=1:continue
        gid,ht,at=[str(int(x)) for x in m.iloc[0]]
        anchors={}
        for p,d in g.groupby("period",sort=False):
            if p not in (1,2):continue
            r=d.iloc[0];anchors[p]={ht:[str(r[k+"_clean_name"]) for k in sl[:5]],at:[str(r[k+"_clean_name"]) for k in sl[5:]]}
        alias=set()
        for k in sl:
            for nc,token,clean in g[[k+"_player_id",k,k+"_clean_name"]].dropna().drop_duplicates().itertuples(index=False,name=None):alias.add((str(nc),str(token),str(clean)))
        items.append((y,cid,gid,ht,at,int(a.loc[cid,"home_score"]),int(a.loc[cid,"away_score"]),anchors,sorted(alias)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:rs=list(ex.map(one,items))
    allres.extend(rs)
    for r in rs:log("CASE",{k:v for k,v in r.items() if k not in ("espn_types","ncaa_tables","examples","html_paths","bundle_keys")})
    log("SOURCE_SCHEMA",next(({k:r[k] for k in ["season","contest_id","bundle_keys","html_paths","ncaa_tables","examples","espn_types","espn_bad_examples"] if k in r} for r in rs if "ncaa_tables" in r),{}))
    summary=dict(season=y,selected=len(chosen),mapped=len(items),ncaa_acquired=sum("ncaa_sha" in r for r in rs),espn_acquired=sum("espn_sha" in r for r in rs),score_match=sum(r.get("score_match",False) for r in rs),starter_match=sum(r.get("starter_match",False) for r in rs),ncaa_sub=sum(r.get("ncaa_sub",0) for r in rs),espn_sub=sum(r.get("espn_sub",0) for r in rs),exact=sum(r.get("exact",0) for r in rs),tol1=sum(r.get("tol1",0) for r in rs),ncaa_only=sum(r.get("ncaa_only",0) for r in rs),espn_only=sum(r.get("espn_only",0) for r in rs),espn_min_pass=sum(r.get("ESPN",{}).get("pass_minutes",False) for r in rs),ncaa_min_pass=sum(r.get("NCAA",{}).get("pass_minutes",False) for r in rs),dual_candidates=sum(r.get("dual_candidate",False) for r in rs))
    log("SUMMARY",summary)
(O/"results.json").write_text(json.dumps(allres,indent=2,default=str))
