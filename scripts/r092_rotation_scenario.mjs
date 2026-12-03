function rotationScenario(players, teamOpportunityBudget, opts={}) {
  const bad=(reason)=>({status:"BLOCKED",reason});
  if(!Array.isArray(players)||players.length<5||!Number.isFinite(teamOpportunityBudget)||teamOpportunityBudget<=0)return bad("invalid team inputs");
  if(new Set(players.map(x=>x.id)).size!==players.length)return bad("duplicate player");
  const valid=x=>x.id&&Number.isFinite(x.expected_minutes)&&x.expected_minutes>=0&&x.expected_minutes<=40&&Number.isFinite(x.usage_per30)&&x.usage_per30>=0&&Array.isArray(x.capability)&&x.capability.length===10&&x.capability.every(Number.isFinite)&&["AVAILABLE","OUT","UNKNOWN"].includes(x.availability);
  if(!players.every(valid))return bad("invalid player input");
  if(players.some(x=>x.availability==="OUT"&&!x.availability_source))return bad("out requires verified evidence");
  if(Math.abs(players.reduce((s,x)=>s+x.expected_minutes,0)-200)>1e-6)return bad("baseline minutes must total 200");
  const active=players.map(x=>x.availability!=="OUT");
  if(active.filter(Boolean).length<5)return bad("fewer than five eligible players");
  const sim=(a,b)=>{
    const dot=a.reduce((s,v,i)=>s+v*b[i],0),n=Math.hypot(...a)*Math.hypot(...b);
    return n>0?Math.max(0,Math.min(1,dot/n)):0;
  };
  const out=players.filter(x=>x.availability==="OUT");
  const compatibility=players.map(x=>out.length?out.reduce((s,y)=>s+y.expected_minutes*(.2+.8*sim(x.capability,y.capability)),0)/Math.max(1,out.reduce((s,y)=>s+y.expected_minutes,0)):1);
  const mins=players.map((x,i)=>active[i]?x.expected_minutes:0);
  const cap=players.map((x,i)=>active[i]?Math.min(40,Number.isFinite(x.minute_cap)?x.minute_cap:40):0);
  if(mins.some((v,i)=>v>cap[i]+1e-8)||cap.reduce((a,b)=>a+b,0)<200-1e-8)return bad("rotation capacity infeasible");
  // Bounded weighted redistribution, no extrapolation beyond available caps.
  function fill(base,limit,weights,budget){
    let x=base.slice(),left=budget-x.reduce((a,b)=>a+b,0);
    if(left< -1e-7)return null;
    for(let n=0;n<100&&left>1e-7;n++){
      let w=weights.map((v,i)=>limit[i]-x[i]>1e-8?Math.max(0,v):0);
      let total=w.reduce((a,b)=>a+b,0);if(total<=0){w=w.map((_,i)=>limit[i]-x[i]>1e-8?1:0);total=w.reduce((a,b)=>a+b,0);}
      if(!total)return null;const d=left;
      x=x.map((v,i)=>v+Math.min(limit[i]-v,d*w[i]/total));left=budget-x.reduce((a,b)=>a+b,0);
    }
    return Math.abs(left)<1e-6?x:null;
  }
  const m=fill(mins,cap,players.map((x,i)=>active[i]?Math.max(1,x.expected_minutes)*compatibility[i]:0),200);
  if(!m)return bad("minute redistribution infeasible");
  const prior=players.map(x=>x.expected_minutes*x.usage_per30/30);
  const denom=prior.reduce((a,b)=>a+b,0);if(denom<=0)return bad("no prior usage exposure");
  const p0=prior.map(x=>x*teamOpportunityBudget/denom);
  // Preserve pre-existing assigned opportunities when possible, then redistribute vacated usage to eligible players.
  const ucap=players.map((x,i)=>active[i]?m[i]*Math.max(x.usage_per30,Number.isFinite(x.usage_cap_per30)?x.usage_cap_per30:1.25*x.usage_per30)/30:0);
  if(ucap.reduce((a,b)=>a+b,0)<teamOpportunityBudget-1e-7)return bad("usage capacity infeasible");
  const base=p0.map((v,i)=>active[i]?Math.min(v,ucap[i]):0);
  const opp=fill(base,ucap,players.map((x,i)=>active[i]?Math.max(.1,m[i]*x.usage_per30/30)*compatibility[i]:0),teamOpportunityBudget);
  if(!opp)return bad("usage redistribution infeasible");
  return {status:"SHADOW_SCENARIO",unknown:players.filter(x=>x.availability==="UNKNOWN").map(x=>x.id),minutes_sum:m.reduce((a,b)=>a+b,0),opportunity_sum:opp.reduce((a,b)=>a+b,0),players:players.map((x,i)=>({id:x.id,minutes:m[i],opportunities:opp[i],delta_minutes:m[i]-x.expected_minutes,delta_opportunities:opp[i]-p0[i],role_compatibility:compatibility[i]}))};
}

export {rotationScenario};
