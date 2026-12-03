import json, pathlib, requests, re, math, statistics as st, concurrent.futures as cf, collections as C, datetime as dt, unicodedata, hashlib
from bs4 import BeautifulSoup
import pandas as pd
P=pathlib.Path("data_recovery_20261203"); OUT=pathlib.Path("research_r080_public"); OUT.mkdir(exist_ok=True)
def write(name,x): (OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False,default=str))
def load(prefix): return [r for f in sorted(P.glob(prefix+"_*.json")) if re.fullmatch(prefix+r"_\d+\.json",f.name) for r in json.loads(f.read_text())]
def get(url,params=None):
 r=requests.get(url,params=params,timeout=30,headers={"User-Agent":"Mozilla/5.0 NCAAB research data reconciliation"});r.raise_for_status();return r
def norm(s):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(s).lower()))
def intid(x):
 try:
  f=float(x);return int(f) if math.isfinite(f) and f.is_integer() else None
 except:return None
scores={r['game_id']:r for r in load('score')}; pairs=C.defaultdict(list)
for r in load('team'):pairs[r['game_id']].append(r)
manifest=json.loads((P/'manifest.json').read_text())
conflict={x['game'] for x in manifest['score_conflicts']}
for k in list(pairs):
 if k in conflict or len(pairs[k])!=2:pairs.pop(k)
# Official NCAA directory: only explicit member links in the directory listing.
url="https://web3.ncaa.org/directory/memberList?division=I&sportCode=MBB&type=12"
members={}; errors=[]
try:
 html=get(url).text;soup=BeautifulSoup(html,'html.parser')
 for a in soup.select('a[href*="orgDetail"]'):
  m=re.search(r'[?&]id=(\d+)',a.get('href','')); name=a.get_text(" ",strip=True)
  if m and name:members[int(m.group(1))]=name
 (OUT/'ncaa_directory_source.html').write_text(html)
except Exception as e:errors.append('directory: '+str(e))
# Independent NCAA-to-ESPN identity bridge from paired NCAA source, strict one-to-one.
ncurl="https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_team_box/ncaa_mbb_team_box_2027.parquet"
nc=pd.read_parquet(__import__('io').BytesIO(get(ncurl).content))
bridge=C.defaultdict(set); inverse=C.defaultdict(set); names={}
for r in nc.to_dict('records'):
 a=intid(r.get('team_ncaa_team_id'));b=intid(r.get('team_espn_team_id'))
 if a and b:bridge[b].add(a);inverse[a].add(b);names[b]=str(r.get('team'))
# ESPN D1 conference group provider corroboration, not NCAA membership certification.
espn=set()
try:
 s=get("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/teams",{"limit":1000,"groups":50}).json()
 for sport in s.get('sports',[]):
  for l in sport.get('leagues',[]):
   for t in l.get('teams',[]):espn.add(int(t['team']['id']))
except Exception as e:errors.append('espn teams: '+str(e))
standing=set()
try:
 s=get("https://site.api.espn.com/apis/v2/sports/basketball/mens-college-basketball/standings",{"season":2027,"group":50}).json()
 def scan(o):
  if isinstance(o,dict):
   if 'team' in o and 'stats' in o and isinstance(o['team'],dict) and 'id' in o['team']:standing.add(int(o['team']['id']))
   for v in o.values():scan(v)
  elif isinstance(o,list):
   for v in o:scan(v)
 scan(s)
except Exception as e:errors.append('standings: '+str(e))
allids={x for r in scores.values() for x in [r['home_id'],r['away_id']]}
membership=[]
for eid in sorted(allids):
 ids=bridge[eid]; nid=next(iter(ids)) if len(ids)==1 else None
 mapped=bool(nid and len(inverse[nid])==1)
 certified=365>=len(members)>=350 and mapped and nid in members
 stat='NCAA_DIRECTORY_ID_MATCH' if certified else 'ESPN_STANDINGS_PROXY' if eid in standing else 'ESPN_GROUP_PROXY' if len(espn)<=370 and eid in espn else 'UNRESOLVED'
 name=next((r['home'] if r['home_id']==eid else r['away'] for r in scores.values() if eid in [r['home_id'],r['away_id']]),'')
 membership.append({'espn_id':eid,'name':name,'ncaa_id':nid,'ncaa_name':members.get(nid),'status':stat,'espn_standings':eid in standing})
cert={r['espn_id'] for r in membership if r['status']=='NCAA_DIRECTORY_ID_MATCH'}
proxy=cert|{r['espn_id'] for r in membership if r['status'] in ['ESPN_STANDINGS_PROXY','ESPN_GROUP_PROXY']}
write('membership.json',membership);write('directory_members.json',members)
# Recover missing team boxes directly from ESPN summaries. Preserve source-conflict quarantines.
missing=[g for g in scores if g not in pairs and g not in conflict]
def retrieve(g):
 r=scores[g]
 try:
  j=get("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary",{"event":g}).json()
  b=j.get('boxscore',{}).get('teams',[]);out=[]
  for t in b:
   team=int(t['team']['id']);ha='home' if team==r['home_id'] else 'away' if team==r['away_id'] else ''
   if not ha:raise ValueError('TEAM_ID')
   sts={v['name']:v.get('displayValue') for v in t.get('statistics',[])}
   def val(*ks):
    for k in ks:
     if k in sts:return int(sts[k])
    raise ValueError('MISSING_'+str(ks))
   def made(k):
    a,b=sts[k].split('-');return int(a),int(b)
   fgm,fga=made('fieldGoalsMade-fieldGoalsAttempted');pm,pa=made('threePointFieldGoalsMade-threePointFieldGoalsAttempted');ftm,fta=made('freeThrowsMade-freeThrowsAttempted')
   pts=r[ha+'_score'];opp='away' if ha=='home' else 'home'
   q={'game_id':g,'season':'2026-27','game_datetime':r['tipoff_utc'],'team_id':team,'team':r[ha],'opponent_id':r[opp+'_id'],'opponent':r[opp],'home_away':ha,'points':pts,'opp_points':r[opp+'_score'],'fgm':fgm,'fga':fga,'three_pm':pm,'three_pa':pa,'ftm':ftm,'fta':fta,'orb':val('offensiveRebounds'),'drb':val('defensiveRebounds'),'tov':val('totalTurnovers','turnovers'),'ast':val('assists'),'stl':val('steals'),'blk':val('blocks'),'pf':val('fouls','personalFouls'),'neutral_site':r['neutral'],'venue_id':r['venue'],'overtime_periods':r['ot'],'ncaa_dual_id':False}
   if 2*fgm+pm+ftm!=pts or not (0<=pm<=pa<=fga and pm<=fgm<=fga and 0<=fgm-pm<=fga-pa and 0<=ftm<=fta):raise ValueError('ARITHMETIC')
   out.append(q)
  if len(out)!=2 or {t['home_away'] for t in out}!={'home','away'}:raise ValueError('PAIR')
  if r['neutral'] is None or r['venue'] is None:raise ValueError('VENUE')
  return g,out,None
 except Exception as e:return g,None,str(e)[:200]
with cf.ThreadPoolExecutor(max_workers=8) as pool: recovery=list(pool.map(retrieve,missing))
new=[];fail=[]
for g,p,e in recovery:
 if p:pairs[g]=p;new.extend(p)
 else:fail.append({'game_id':g,'reason':e})
write('new_boxes.json',new);write('box_failures.json',fail)
# Player validation re-audit, with minute formats and team totals tied to exact scoreboard.
player_rows=load('player'); strict={}; rejected=C.Counter(); group=C.defaultdict(list)
for r in player_rows:
 g=intid(r.get('espn_game_id'));t=intid(r.get('team_espn_team_id'));p=intid(r.get('player_id'))
 if not(g and t and p):rejected['missing_ID']+=1;continue
 if g not in scores or t not in [scores[g]['home_id'],scores[g]['away_id']]:rejected['unmatched_game_team']+=1;continue
 try:
  mins=float(r['mins']);pts=float(r['pts'])
  if not(math.isfinite(mins) and math.isfinite(pts) and 0<=mins<=40+5*scores[g]['ot'] and pts>=0 and pts.is_integer()):raise ValueError()
 except:rejected['minutes_points_invalid']+=1;continue
 key=(g,t,p)
 if key in strict:rejected['duplicate']+=1;continue
 strict[key]=r;group[g,t].append((p,mins,pts,r))
complete={}
for (g,t),rows in group.items():
 s=scores[g];target=s['home_score'] if t==s['home_id'] else s['away_score']
 if sum(x[2] for x in rows)==target and abs(sum(x[1] for x in rows)-(200+25*s['ot']))<=2:complete[g,t]=rows
# Detect retrospective rotation changes without claiming injury: previous three team games and current observed minutes.
rotation=[];by=C.defaultdict(list)
for (g,t),rs in sorted(complete.items(),key=lambda q:(scores[q[0][0]]['tipoff_utc'],q[0])):
 history=by[t]; date=scores[g]['date'];prior=[q for q in history if q[0]<date][-3:]
 if len(prior)==3:
  last=C.defaultdict(float)
  for _,ro in prior:
   for k,v in ro.items():last[k]+=v/3
  cur={x[0]:x[1] for x in rs}
  lost=sum(v for k,v in last.items() if v>=15 and cur.get(k,0)<=5)
  gain=sum(max(0,v-last.get(k,0)) for k,v in cur.items() if v>=15)
  rotation.append({'game_id':g,'team_id':t,'date':date,'prior_core_minutes_low_or_absent':round(lost,2),'new_minutes_gain':round(gain,2),'status':'POSTGAME_DIAGNOSTIC_NOT_PREGAME_AVAILABILITY'})
 history.append((date,{x[0]:x[1] for x in rs}))
write('rotation_events.json',rotation)
# Build chronological team game features. Replay all matched source D1 proxy games with common prior minimum.
def pos(t):return t['fga']-t['orb']+t['tov']+.475*t['fta']
def div(a,b):return a/b if b else 0.
def features(t,o,P):
 return [P*40/(40+5*t['overtime_periods']),100*t['points']/P,100*o['points']/P,div(t['fgm']+.5*t['three_pm'],t['fga']),div(t['fga']-t['three_pa'],t['fga']),div(t['fgm']-t['three_pm'],t['fga']-t['three_pa']),div(t['three_pm'],t['three_pa']),div(t['fta'],t['fga']),div(t['ftm'],t['fta']),div(t['orb'],max(1,t['fga']-t['fgm'])),div(t['tov'],P),div(o['fgm']+.5*o['three_pm'],o['fga']),div(o['fgm']-o['three_pm'],o['fga']-o['three_pa']),div(o['three_pm'],o['three_pa']),div(o['fta'],o['fga']),div(o['orb'],max(1,o['fga']-o['fgm'])),div(o['tov'],P),div(o['fga']-o['three_pa'],o['fga'])]
games=[]
for g,p in pairs.items():
 if g not in scores:continue
 s=scores[g];h=next((t for t in p if t['home_away']=='home'),None);a=next((t for t in p if t['home_away']=='away'),None)
 if not h or not a or h['points']!=s['home_score'] or a['points']!=s['away_score'] or h['team_id']!=s['home_id'] or a['team_id']!=s['away_id']:continue
 P0=(pos(h)+pos(a))/2
 if P0<=0:continue
 games.append((s['date'],g,h,a,features(h,a,P0),features(a,h,P0),s['neutral']))
games.sort();cohort=cert if len(cert)>=330 else proxy
# If no reliable provider list, do not silently claim D1. Fail closed for replay.
gate='NCAA_ID_CERTIFIED' if cohort==cert and len(cert)>=330 else 'D1_PROVIDER_PROXY' if len(cohort)>=330 else 'NO_RELIABLE_POPULATION'
H=C.defaultdict(list);replays=[];daygroups=C.defaultdict(list)
for g in games:daygroups[g[0]].append(g)
def mean(rows,k):return st.mean(x[2][k] for x in rows)
def clip(x,a,b):return min(b,max(a,x))
for date,gs in sorted(daygroups.items()):
 hist=[x for t,ls in H.items() for x in ls]
 if not hist: 
  for _,g,h,a,hf,af,n in gs:H[h['team_id']].append((date,a['team_id'],hf));H[a['team_id']].append((date,h['team_id'],af))
  continue
 league=[mean(hist,k) for k in range(18)];mu=(league[1]+league[2])/2
 # three recursive layers, weighted L5/L10 variant, and unweighted full model.
 def network(window):
  O={t:0. for t in H};D=O.copy()
  def weights(ls):
   if window=='REC8':
    l5=ls[-5:];l10=ls[-10:];return [(x,.5/len(l10)+(.5/len(l5) if i>=len(l10)-len(l5) else 0)) for i,x in enumerate(l10)]
   z=ls if not window else ls[-window:];return [(x,1/len(z)) for x in z]
  W={t:weights(ls) for t,ls in H.items() if ls}
  for _ in range(3):
   O1={};D1={}
   for t,w in W.items():
    n=min(len(H[t]),10) if window=='REC8' else min(len(H[t]),window) if window else len(H[t]);sh=n/(n+5)
    O1[t]=sh*sum(v*(x[2][1]-mu-D.get(x[1],0)) for x,v in w);D1[t]=sh*sum(v*(x[2][2]-mu-O.get(x[1],0)) for x,v in w)
   O,D=O1,D1
  return O,D
 networks={str(w):network(w) for w in [0,3,5,7,10,'REC8']}
 O,D=networks['0']
 def pf(t,o):
  l=H[t];q=H[o]
  # Opponent-specific volume and conversion, equal offense/defense blend shrunk by games.
  def m(k,oppk):return (mean(l,k)+mean(q,oppk))/2
  return [clip(m(4,17),.25,.85),clip(m(5,12),.25,.78),clip(m(6,13),.12,.60),clip(m(7,14),.05,.85),clip(mean(l,8),.4,.96),clip(m(9,15),.03,.65),clip(m(10,16),.03,.38)]
 def calc(P,c):
  share2,two,three,ft,ftp,orb,tov=c;fg=share2*two+(1-share2)*three
  fga=P*(1-tov)/max(.3,1+.475*ft-orb*(1-fg));return fga*(2*share2*two+3*(1-share2)*three+ft*ftp)
 for _,g,h,a,hf,af,neutral in gs:
  t,u=h['team_id'],a['team_id']
  if gate=='NO_RELIABLE_POPULATION' or t not in cohort or u not in cohort or min(len(H[t]),len(H[u]))<3:continue
  P0=(mean(H[t],0)+mean(H[u],0))/2; home=0 if neutral else 1.35
  preds={}
  for w,(o,d) in networks.items():
   ph=(mu+o[t]+d[u])*P0/100+home;pa=(mu+o[u]+d[t])*P0/100-home
   preds['NET_'+w]=[ph,pa]
  bh,ba=preds['NET_0'];hm,am=bh-ba,bh+ba
  for win in [3,5,7,10]:
   for weight in [.25,.5,.75,1.0]:
    ph,pa=preds['NET_'+str(win)];preds[f'W{win}_{weight}']=[bh+weight*(ph-bh),ba+weight*(pa-ba)]
  hc,ac=pf(t,u),pf(u,t);ph=calc(P0,hc)+home;pa=calc(P0,ac)-home
  preds['PF_ACCESS']=[ph,pa];preds['REC8_COMPONENT_BLEND']=[(preds['NET_REC8'][0]+ph)/2,(preds['NET_REC8'][1]+pa)/2]
  # OMI-style opponent-specific suppression correction versus score-only network, not exact PF4.
  for w in [.25,.5,.75]:preds[f'ACCESS_BLEND_{w}']=[bh+w*(ph-bh),ba+w*(pa-ba)]
  # Stress sensitivity: 3P accuracy +/-5pp and alternative path, frozen prior only.
  hlow=hc.copy();hlow[2]=clip(hlow[2]-.05,.12,.60);alow=ac.copy();alow[2]=clip(alow[2]-.05,.12,.60)
  hs=calc(P0,hc)-calc(P0,hlow);aas=calc(P0,ac)-calc(P0,alow)
  replays.append({'date':date,'game_id':g,'home':h['team'],'away':a['team'],'actual_home':h['points'],'actual_away':a['points'],'n_home':len(H[t]),'n_away':len(H[u]),'predictions':preds,'h2p_gap':hc[1]-ac[1],'h3p_gap':hc[2]-ac[2],'h3p_vol':1-hc[0],'a3p_vol':1-ac[0],'h_tov_gap':ac[6]-hc[6],'h_orb_gap':hc[5]-ac[5],'home_3p_stress':hs,'away_3p_stress':aas})
 # only after complete date forecasts
 for _,g,h,a,hf,af,n in gs:H[h['team_id']].append((date,a['team_id'],hf));H[a['team_id']].append((date,h['team_id'],af))
def metric(rs,k):
 e=[];t=[];win=bl=bp=bc=0;be=[];n=0
 for r in rs:
  h,a=r['predictions'][k];m=h-a;actual=r['actual_home']-r['actual_away'];e.append(abs(m-actual));t.append(abs(h+a-r['actual_home']-r['actual_away']));win+=int(m*actual>0);n+=1
  if abs(actual)>=25:bl+=1;be.append(abs(m-actual))
  if abs(m)>=25:bp+=1;bc+=int(abs(actual)>=25 and m*actual>0)
 return {'n':n,'margin_mae':st.mean(e) if e else None,'total_mae':st.mean(t) if t else None,'winner_accuracy':win/n if n else None,'blowout_n':bl,'blowout_mae':st.mean(be) if be else None,'pred25':bp,'correct25':bc,'recall25':bc/bl if bl else None,'precision25':bc/bp if bp else None}
dev=[r for r in replays if r['date']<='2026-11-21'];test=[r for r in replays if r['date']>'2026-11-21'];models=list(replays[0]['predictions']) if replays else []
metrics=[{'model':k,'dev':metric(dev,k),'hold':metric(test,k),'all':metric(replays,k)} for k in models]
rec=[x for x in metrics if re.match(r'W\d',x['model'])]
objectives={}
for key,rev in [('margin_mae',False),('total_mae',False),('winner_accuracy',True),('blowout_mae',False)]:
 cand=[x for x in rec if x['dev'][key] is not None]
 if cand:objectives[key]=sorted(cand,key=lambda x:x['dev'][key],reverse=rev)[0]
# FVI/RBI fixed thresholds; held-out directional, no odds.
risk=[]
for part,rs in [('dev',dev),('hold',test)]:
 for r in rs:
  h,a=r['predictions']['NET_0'];m=h-a;actual=r['actual_home']-r['actual_away'];sgn=1 if m>=0 else -1;stress=r['home_3p_stress'] if sgn==1 else r['away_3p_stress'];vol=r['h3p_vol'] if sgn==1 else r['a3p_vol'];risk.append({'part':part,'m':abs(m),'wrong':int(m*actual<0),'rb15':int(sgn*actual-abs(m)>=15),'shortfall':sgn*actual-abs(m),'risk':vol>=.40 and stress>=4,'access':sgn*r['h2p_gap']>=.05,'tov':sgn*r['h_tov_gap']>=.03,'orb':sgn*r['h_orb_gap']>=.04})
coh=[]
for part in ['dev','hold']:
 for lo,hi in [(0,10),(10,20),(20,999)]:
  z=[x for x in risk if x['part']==part and lo<=x['m']<hi]
  for f in ['risk','access','tov','orb']:
   for v in [True,False]:
    q=[x for x in z if x[f]==v]
    if q:coh.append({'split':part,'margin_band':f'{lo}-{hi}','signal':f,'flag':v,'n':len(q),'wrong':st.mean(x['wrong'] for x in q),'rb15':st.mean(x['rb15'] for x in q),'signed_error':st.mean(x['shortfall'] for x in q)})
for i in range(0,len(replays),100):write(f'replay_{i//100:03}.json',replays[i:i+100])
write('metrics.json',metrics);write('objective_selection.json',objectives);write('cohorts.json',coh)
summary={'official_directory_links':len(members),'ncaa_certified_espn_ids':len(cert),'espn_team_endpoint_count':len(espn),'espn_standings_ids':len(standing),'cohort_ids':len(cohort),'cohort_status':gate,'source_errors':errors,'scores':len(scores),'d1_source_final_pairs':sum(r['home_id'] in cohort and r['away_id'] in cohort for r in scores.values()),'missing_attempted':len(missing),'recovered_box_games':len(new)//2,'unrecovered':len(fail),'score_conflict_games':len(conflict),'player_raw':len(player_rows),'player_strict':len(strict),'player_rejections':dict(rejected),'complete_team_player_games':len(complete),'complete_player_rows':sum(len(x) for x in complete.values()),'rotation_diagnostics':len(rotation),'both_team_player_games':sum((g,r['home_id']) in complete and (g,r['away_id']) in complete for g,r in scores.items()),'replay_n':len(replays),'development_n':len(dev),'later_holdout_n':len(test),'replay_chunks':(len(replays)+99)//100,'method':'Date-blocked research only; no market used; current-season data; additive 3-layer network and REC/PF/OMI-style challengers, not exact archived models; holdout later date block but reused season; no injury inferences. All prior source availability timestamps unknown.'}
write('summary.json',summary);print(json.dumps(summary))
