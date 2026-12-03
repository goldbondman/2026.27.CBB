// CPI-1 R092 prepared-input scorer. No automatic promotion.
const finite=x=>typeof x==="number"&&Number.isFinite(x);
function p200(a){let x=a.map(v=>Math.max(0,Math.min(40,v)));if(x.length<5||x.reduce((s,v)=>s+v,0)<=0)return null;for(let k=0;k<50;k++){let d=200-x.reduce((s,v)=>s+v,0);if(Math.abs(d)<1e-7)return x;let f=x.map(v=>d>0?v<40-1e-9:v>1e-9),n=f.filter(Boolean).length;if(!n)break;x=x.map((v,i)=>f[i]?Math.max(0,Math.min(40,v+d/n)):v)}return Math.abs(x.reduce((s,v)=>s+v,0)-200)<1e-4?x:null}
const validvec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(finite);
function side(t){
 if(!t||!finite(t.top)||!finite(t.pace)||t.pace<=0||!Number.isInteger(t.prior_games)||t.prior_games<3||!Array.isArray(t.players)||t.players.length<5)throw Error("missing team evidence");
 if(new Set(t.players.map(p=>p.id)).size!==t.players.length)throw Error("duplicate players");
 for(let p of t.players)if(!p.id||![p.mean,p.recent,p.last].every(x=>finite(x)&&x>=0&&x<=40)||!validvec(p.base,14)||p.base.some((x,i)=>x<0||(i>=10&&x>1))||!validvec(p.rel,14)||p.rel.some(x=>Math.abs(x)>1))throw Error("invalid player rate or minutes");
 const m=p200(t.players.map(p=>p.mean)),r=p200(t.players.map(p=>.5*p.recent+.5*p.last));if(!m||!r)throw Error("rotation projection failed");
 const adj=t.players.map(p=>p.base.map((x,i)=>i<10?Math.max(0,x*(1+.5*p.rel[i])):Math.max(0,Math.min(1,x+.5*p.rel[i]))));
 const points=z=>2*z[0]*z[10]+2*z[1]*z[11]+3*z[2]*z[12]+z[3]*z[13];
 const sum=(mins,rates)=>mins.reduce((s,v,i)=>s+v/30*points(rates[i])*t.pace/70,0);
 const base=sum(m,t.players.map(p=>p.base)),player=sum(m,adj),recent=sum(r,adj);
 return {top:t.top,base,player,recent,minutes:m,recency_minutes:r,prior_games:t.prior_games};
}
function scoreCPI(input){
 try{
 if(!input||input.schema!=="R092_PREPARED_V1"||input.market_blind!=="PASS"||!input.game_id||!input.cycle||!input.source_snapshot||!/^[a-f0-9]{64}$/i.test(input.input_hash||""))throw Error("input contract");
 const timestamp=x=>typeof x==="string"&&/(Z|[+-]\d\d:\d\d)$/.test(x)&&Number.isFinite(Date.parse(x));
 if(![input.cutoff_utc,input.source_observed_utc,input.tipoff_utc,input.frozen_at_utc].every(timestamp)||Date.parse(input.source_observed_utc)>Date.parse(input.cutoff_utc)||Date.parse(input.cutoff_utc)>Date.parse(input.frozen_at_utc)||Date.parse(input.frozen_at_utc)>=Date.parse(input.tipoff_utc))throw Error("source/cutoff/freeze order");
 const forbidden=/(^|_)(spread|odds|sportsbook|market_line|moneyline|implied_probability|actual|outcome|result)(_|$)/i;
 function check(x){if(x&&typeof x==="object")for(const [k,v] of Object.entries(x)){if(forbidden.test(k))throw Error("forbidden input field");check(v)}}
 check(input);
 if(input.home_id===input.away_id||!input.home_id||!input.away_id)throw Error("identity");
 if(input.feature_parity!=="VERIFIED_R092"||input.availability_review!=="DOCUMENTED")throw Error("feature parity or availability review missing");
 const h=side(input.home),a=side(input.away);
 const forecasts={};for(const [k,fn] of Object.entries({R092_TOP:x=>x.top,R092_PLAYER_BASE:x=>x.base,R092_PLAYER:x=>x.player,R092_PLAYER_RECENCY:x=>x.recent,R092_BLEND25:x=>.75*x.top+.25*x.player,R092_BLEND50:x=>.5*x.top+.5*x.player,R094_BLEND75:x=>.25*x.top+.75*x.player,R092_DELTA50:x=>x.top+.5*(x.player-x.base)})){
 const home=fn(h),away=fn(a);forecasts[k]={home,away,margin:home-away,total:home+away,production_weight:0}}
 return {status:"SHADOW_ONLY",game_id:input.game_id,cycle:input.cycle,input_hash:input.input_hash,forecasts,home_minutes:h.minutes,away_minutes:a.minutes};
 }catch(e){return {status:"BLOCKED",reason:e.message}}
}

export {scoreCPI};
