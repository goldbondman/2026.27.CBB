"""Incremental raw acquisition: compare git tree blob IDs, retrieve only changes, preserve immutable versions."""
import pathlib,json,subprocess,gzip,hashlib,datetime,sys
C=pathlib.Path("research/r105_checkpoint");O=pathlib.Path("r105_delta");O.mkdir(exist_ok=True);(O/"raw").mkdir(exist_ok=True)
base=json.loads((C/"baseline.json").read_text());latest=C/"latest_2027.json"
old=json.loads(latest.read_text())["source_commit"] if latest.exists() else next(r["source_commit"] for r in base["seasons"] if r["season"]==2027)
remote="https://github.com/sportsdataverse/ncaa-mbb-hoops-raw.git"
def git(*a):return subprocess.check_output(["git","-C","upstream",*a])
new=subprocess.check_output(["git","ls-remote",remote,"refs/heads/main"]).decode().split()[0]
out={"old":old,"new":new,"checked_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"status":"UNCHANGED","added":0,"changed":0,"deleted":0,"records":[]}
if new!=old:
 subprocess.run(["git","init","-q","upstream"],check=True)
 git("remote","add","origin",remote)
 git("config","remote.origin.promisor","true");git("config","remote.origin.partialclonefilter","blob:none")
 for commit in {old,new}:git("fetch","--quiet","--depth=1","--filter=blob:none","origin",commit)
 def tree(commit):
  x={}
  for line in git("ls-tree","-r",commit,"mbb/raw/2027/").decode().splitlines():
   meta,p=line.split("\t",1)
   if p.endswith(".json.gz"):x[p]=meta.split()[2]
  return x
 a,b=tree(old),tree(new);added=sorted(b.keys()-a.keys());deleted=sorted(a.keys()-b.keys());changed=sorted(k for k in a.keys()&b.keys() if a[k]!=b[k])
 out.update(added=len(added),changed=len(changed),deleted=len(deleted),removed_paths=deleted,status="DELTA")
 for p in added+changed:
  raw=git("show",new+":"+p);v=json.loads(gzip.decompress(raw));cid=pathlib.Path(p).name.split(".")[0]
  if str(v.get("contest_id"))!=cid or not all(k in v.get("pages",{}) for k in ("play_by_play","box_score","individual_stats")):raise ValueError("invalid delta "+p)
  target=O/"raw"/pathlib.Path(p).name;target.write_bytes(raw)
  out["records"].append({"contest_id":cid,"blob_sha":b[p],"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),"previous_blob":a.get(p),"status":"L0_PENDING_REVALIDATION","captured_at":v.get("captured_at")})
 # Never silently delete prior data; corrections/new games stay L0 pending independent certification.
 if deleted:out["status"]="DELTA_WITH_REMOVALS_QUARANTINED"
(O/"manifest.json").write_text(json.dumps(out,indent=2))
print("DELTA",json.dumps({k:v for k,v in out.items() if k not in ("records","removed_paths")}),flush=True)
