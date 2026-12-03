"""NCAA-only classification; no production data. Fast lxml parser reproduces frozen R104 elapsed rules."""
import pathlib,sys,gzip,json,re,unicodedata,collections,hashlib,csv,os
from lxml import html
Y=int(sys.argv[1]);SH=int(sys.argv[2]);N=int(sys.argv[3]);ROOT=pathlib.Path(sys.argv[4]);O=pathlib.Path("r105_classified");O.mkdir(exist_ok=True)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',str(s)).casefold() if c.isalnum())
def alias(s):return norm(re.sub(r'\s+(?:jr\.?|sr\.?|ii|iii|iv|v)$','',str(s),flags=re.I))
def text(e):return ' '.join(' '.join(e.itertext()).split())
def clock(s):
 m=re.fullmatch(r'(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.(\d+))?',str(s).strip())
 if m:return int(m[1])*60+int(m[2])+(int(m[3])/100 if m[3] else float('0.'+m[4]) if m[4] else 0)
def rows(t):return [(tr,[text(c) for c in tr.xpath('./td|./th')]) for tr in t.xpath('.//tr')]
def parse(b):
 ro=[];mins={};ev=[];subs=[];bad=[];periods=[]
 for t in html.fromstring(b['pages']['individual_stats']).xpath('//table'):
  rr=rows(t)
  if not rr or not {'Name','MP'}.issubset(rr[0][1]):continue
  team={};ix=rr[0][1].index('MP')
  for tr,c in rr[1:]:
   aa=tr.xpath('.//a[contains(@href,"/players/")]')
   if not aa or len(c)<=ix:continue
   pid=aa[0].get('href').split('/')[-1];sec=clock(c[ix])
   if sec is None:continue
   team[pid]=text(aa[0]);mins[pid]=sec
  if team:ro.append(team)
 if len(ro)!=2:raise ValueError('roster_tables_'+str(len(ro)))
 for t in html.fromstring(b['pages']['play_by_play']).xpath('//table'):
  rr=rows(t)
  if rr and len(rr[0][1])==4 and rr[0][1][0]=='Time' and rr[0][1][2]=='Score':periods.append(rr)
 if len(periods)!=2:raise ValueError('non_regulation_or_pbp_tables_'+str(len(periods)))
 maps=[];als=[]
 for tm in ro:
  d=collections.defaultdict(list);a=collections.defaultdict(list)
  for k,v in tm.items():d[norm(v)].append(k);a[alias(v)].append(k)
  maps.append(d);als.append(a)
 for p,rr in enumerate(periods,1):
  for tr,c in rr[1:]:
   if len(c)!=4:continue
   tm=clock(c[0])
   if tm is None:continue
   for j,col in [(0,1),(1,3)]:
    s=c[col];m=re.search(r'(?:substitution|subbing|sub)\s+(in|out)\b',s,re.I);d=m[1].upper() if m else None;nm=s.split(',')[0].strip();pp=maps[j].get(norm(nm)) or als[j].get(alias(nm),[])
    if len(pp)==1:
     r=(p,tm,j,d or 'ACT',pp[0]);ev.append(r)
     if d:subs.append(r)
    elif d:bad.append((p,tm,j,s))
 official=None
 for t in html.fromstring(b['pages']['box_score']).xpath('//table'):
  rr=rows(t)
  if len(rr)>=3 and rr[0][1]==['','1','2','S']:
   try:official=tuple(int(rr[i][1][-1]) for i in (1,2));break
   except (ValueError,IndexError):pass
 return ro,mins,ev,subs,bad,official
def replay(events,oracle):
 mins=collections.Counter();err=collections.Counter();intervals=[];anchors={}
 for p in (1,2):
  es=[r for r in events if r[0]==p];state=[]
  if not es:err['no_period']+=1;continue
  for j in (0,1):
   first={}
   for _,t,k,d,pid in es:
    if k==j:first.setdefault(pid,d)
   st={pid for pid,d in first.items() if d!='IN'};state.append(st)
   if len(st)!=5:err['initial_not_five']+=1
  anchors[p]=[sorted(x) for x in state]
  if any(len(x)!=5 for x in state):continue
  groups=collections.defaultdict(list)
  for r in es:groups[r[1]].append(r)
  prev=1200
  for tm,rs in sorted(groups.items(),reverse=True):
   if tm>prev or tm<0:err['clock']+=1;continue
   if prev>tm:
    if any(len(x)!=5 for x in state):err['elapsed_not_five']+=1
    for st in state:
     for pid in st:mins[pid]+=prev-tm
    intervals.append([p,prev,tm,[sorted(x) for x in state]])
   pre=[st.copy() for st in state];actors=[]
   for _,_,j,d,pid in rs:
    if d=='IN':
     if pid in state[j]:err['duplicate_in']+=1
     state[j].add(pid)
    elif d=='OUT':
     if pid not in state[j]:err['out_absent']+=1
     state[j].discard(pid)
    elif pid not in state[j]:actors.append((j,pid))
   for j,pid in actors:
    if pid in pre[j] or pid in state[j]:err['same_clock_actor_order']+=1
    else:err['actor_absent']+=1
   if any(len(x)!=5 for x in state):err['post_clock_not_five']+=1
   prev=tm
  if prev>0:
   if any(len(x)!=5 for x in state):err['elapsed_not_five']+=1
   for st in state:
    for pid in st:mins[pid]+=prev
   intervals.append([p,prev,0,[sorted(x) for x in state]])
 pos={p for p,m in oracle.items() if m>0};obs={p for p,m in mins.items() if m>1e-6};ee=[abs(mins[p]-oracle[p]) for p in pos|obs if p in oracle];coverage=sum(i[1]-i[2] for i in intervals)
 integ=abs(coverage-2400)<1e-6 and all(v==0 for k,v in err.items() if k not in ('actor_absent','same_clock_actor_order'))
 passed=bool(integ and pos==obs and ee and max(ee)<=1.01)
 return dict(coverage=coverage,integrity=integ,minutes_pass=passed,missing=len(pos^obs),max_sec=max(ee) if ee else None,actor_absent=err['actor_absent'],same_clock_order=err['same_clock_actor_order'],errors=dict(err)),intervals
files=sorted(ROOT.rglob('*.json.gz'));files=[p for p in files if int(hashlib.sha256(p.name.encode()).hexdigest()[:8],16)%N==SH]
# Map R102 official schedule scores. Use only matched regulation games; never treat OT as regulation.
audit=next(pathlib.Path("r102_input").rglob(f"audit_{Y}.csv"))
with audit.open() as f:ref={r['contest_id']:r for r in csv.DictReader(f)}
out=[];interval_path=O/f"intervals_{Y}_{SH}.jsonl.gz"
with gzip.open(interval_path,'wt') as w:
 for p in files:
  cid=p.name.split('.')[0];r=dict(season=Y,contest_id=cid,level='L0',reason='')
  try:
   b=json.loads(gzip.decompress(p.read_bytes()));refrow=ref.get(cid,{})
   if refrow.get('regulation','').lower()!='true':raise ValueError('nonregulation_or_unverified')
   ro,mi,ev,su,bad,score=parse(b);r.update(subs=len(su),unparsed=len(bad),score_match=score==tuple(int(float(refrow[k])) for k in ('home_score','away_score')) or score==tuple(int(float(refrow[k])) for k in ('away_score','home_score')))
   # Official score order not independently linked in raw archive; same-score pair only; orientation unverified.
   qa,it=replay(ev,mi);r.update(qa)
   if r['score_match'] and not bad and qa['minutes_pass']:
    r['level']='L1';w.write(json.dumps(dict(contest_id=cid,season=Y,intervals=it,actor_absent=qa['actor_absent'],same_clock_order=qa['same_clock_order']))+'\n')
   else:r['reason']='score_substitution_or_minutes_failure'
  except Exception as e:r['reason']=str(e)
  out.append(r)
(O/f"cases_{Y}_{SH}.json").write_text(json.dumps(out))
summ=dict(season=Y,shard=SH,n=len(out),L1=sum(x['level']=='L1' for x in out),L0=sum(x['level']=='L0' for x in out),errors=dict(collections.Counter(x['reason'] for x in out if x['reason'])))
print("CLASSIFY",json.dumps(summ),flush=True)
(O/f"summary_{Y}_{SH}.json").write_text(json.dumps(summ))
