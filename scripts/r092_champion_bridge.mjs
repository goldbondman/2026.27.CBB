function pairedBridge(records, outcomes, spec) {
  const forbidden = /(^|_)(odds|spread|sportsbook|market_line|moneyline|implied_probability)(_|$)/i;
  const finite = x=>typeof x==="number" && Number.isFinite(x);
  const iso = x=>typeof x==="string" && /^\d{4}-\d\d-\d\dT/.test(x) && Number.isFinite(Date.parse(x)) && /(?:Z|[+-]\d\d:\d\d)$/.test(x);
  const exact=(r,m)=>r.model_id===m.id && r.version===m.version;
  const issues=[],valid=new Map(),settled=new Map();
  const modelKey=r=>exact(r,spec.champion)?"champion":exact(r,spec.player_base)?"base":exact(r,spec.player_adjusted)?"adjusted":null;
  if(new Set([spec.champion,spec.player_base,spec.player_adjusted].map(x=>x.id+"|"+x.version)).size!==3)throw Error("three distinct pinned models required");
  for(const a of outcomes){
    if(!a.game_id||!a.source||!finite(a.home_score)||!finite(a.away_score)||a.home_score<0||a.away_score<0)continue;
    if(settled.has(a.game_id))settled.set(a.game_id,null);else settled.set(a.game_id,a);
  }
  for(const r of records){
    const model=modelKey(r);if(!model)continue;
    const k=JSON.stringify([r.game_id,r.cycle,r.cutoff_utc,r.tipoff_utc,r.home_id,r.away_id]);const group=valid.get(k)||{};valid.set(k,group);
    if(!r.game_id||!r.cycle||!r.forecast_id||!r.home_id||!r.away_id||r.home_id===r.away_id||!iso(r.cutoff_utc)||!iso(r.frozen_at_utc)||!iso(r.tipoff_utc)||Date.parse(r.cutoff_utc)>Date.parse(r.frozen_at_utc)||Date.parse(r.frozen_at_utc)>=Date.parse(r.tipoff_utc)||r.market_blind_status!=="PASS"||r.status!=="FROZEN"||!/^[0-9a-f]{64}$/i.test(r.input_hash||"")||!r.source_snapshot||!finite(r.home_score)||!finite(r.away_score)||Object.keys(r).some(k=>forbidden.test(k))){group.invalid=true;issues.push([r.forecast_id,"bad provenance or feature contract"]);continue;}
    if(group[model]){group.invalid=true;issues.push([r.forecast_id,"duplicate model key"]);continue;}
    group[model]=r;
  }
  const paired=[];
  for(const g of valid.values()){
    if(g.invalid||!g.champion||!g.base||!g.adjusted)continue;
    const a=settled.get(g.champion.game_id);if(!a||a.home_id!==g.champion.home_id||a.away_id!==g.champion.away_id)continue;
    const c=g.champion,b=g.base,p=g.adjusted;
    if(b.input_hash!==p.input_hash||b.source_snapshot!==p.source_snapshot)continue;
    paired.push({game_id:c.game_id,cycle:c.cycle,champion_id:c.forecast_id,base_id:b.forecast_id,adjusted_id:p.forecast_id,actual:[a.home_score,a.away_score],champion:[c.home_score,c.away_score],base:[b.home_score,b.away_score],adjusted:[p.home_score,p.away_score]});
  }
  const scores=[0,.1,.25,.5,1].map(w=>{
    let m=0,t=0,s=0,win=0;for(const p of paired){const x=p.champion.map((v,i)=>v+w*(p.adjusted[i]-p.base[i]));const y=p.actual;m+=Math.abs(x[0]-x[1]-(y[0]-y[1]));t+=Math.abs(x[0]+x[1]-y[0]-y[1]);s+=(Math.abs(x[0]-y[0])+Math.abs(x[1]-y[1]))/2;win+=(x[0]===x[1]?0.5:Number((x[0]>x[1])===(y[0]>y[1])));}
    const n=paired.length;return {weight:w,n,margin_mae:n?m/n:null,total_mae:n?t/n:null,score_mae:n?s/n:null,winner_accuracy:n?win/n:null};
  });
  return {paired,issues,scores};
}

export {pairedBridge};
// CLI: node scripts/r092_champion_bridge.mjs input.json output.json
import {readFileSync,writeFileSync} from "node:fs";
if(process.argv.length===4){const x=JSON.parse(readFileSync(process.argv[2],"utf8"));writeFileSync(process.argv[3],JSON.stringify(pairedBridge(x.records,x.outcomes,x.spec),null,2));}
