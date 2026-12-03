// MPI-1 research-only prepared-input scorer. No market, outcome, ingestion or live champion integration.
function clamp(x,a,b){return Math.max(a,Math.min(b,x))}

function pts(p,x){let s=clamp(x.s,.05,.8),ft=clamp(x.ft,.05,.8),orb=clamp(x.orb,0,.6),to=clamp(x.to,.05,.4),two=clamp(x.two,.25,.8),three=clamp(x.three,.12,.6),ftp=clamp(x.ftp,.4,.95),fg=(1-s)*two+s*three,fga=p*(1-to-.475*ft)/(1-orb*(1-fg));return fga*(2*(1-s)*two+3*s*three)+p*ft*ftp}

function scenarios(){let spec=[];for(let delta of [-5,-3,3,5])spec.push({name:"PACE "+delta,p:delta});for(let [k,ds] of [["two",[-.05,-.03,.03,.05]],["three",[-.05,-.03,.03,.05]],["to",[-.02,.02]],["orb",[-.05,.05]],["ft",[-.04,.04]],["s",[-.05,.05]]])for(let delta of ds)for(let j of [0,1])spec.push({name:`${j?"A":"H"} ${k} ${delta}`,j,changes:{[k]:delta}});for(let j of [0,1]){spec.push({name:`${j?"A":"H"} DENIAL`,j,changes:{two:-.05,three:-.05,to:.02}});spec.push({name:`${j?"A":"H"} DENIAL SHIFT`,j,changes:{two:-.05,three:-.05,to:.02,s:.05}});spec.push({name:`${j?"A":"H"} DENIAL SLOW`,p:-3,j,changes:{two:-.05,three:-.05,to:.02}});spec.push({name:`${j?"A":"H"} DENIAL FAST`,p:3,j,changes:{two:-.05,three:-.05,to:.02}})}for(let delta of [-.03,.03])spec.push({name:"BOTH SHOOTING "+delta,both:{two:delta,three:delta}});spec.push({name:"BOTH PRESSURE",both:{to:.02},p:3});spec.push({name:"BOTH SLOW SHOOTING",both:{two:-.03,three:-.03},p:-3});return spec}

function score(x){
 const keys=["s","ft","orb","to","two","three","ftp"],allowed=["gameId","tipoff","freeze","available","inputHash","pace","home","away","consHome","consAway","champHome","champAway","dcsMargins"];
 if(!x||Object.keys(x).some(k=>!allowed.includes(k)))throw Error("unexpected input");
 if(!x.gameId||!x.inputHash)throw Error("identity/hash required");
 let [a,f,t]=[x.available,x.freeze,x.tipoff].map(v=>typeof v==="string"&&/(Z|[+-]\d\d:\d\d)$/.test(v)?Date.parse(v):NaN);if(!(Number.isFinite(a)&&Number.isFinite(f)&&Number.isFinite(t)&&a<=f&&f<t))throw Error("invalid cutoff");
 if(![x.pace,x.consHome,x.consAway,x.champHome,x.champAway].every(Number.isFinite)||x.pace<50||x.pace>90)throw Error("missing/bad parent");
 for(let side of [x.home,x.away]){if(!side||Object.keys(side).length!==7||Object.keys(side).some(k=>!keys.includes(k))||keys.some(k=>!Number.isFinite(side[k])||side[k]<0||side[k]>1))throw Error("invalid side rates")}
 if(Math.abs(pts(x.pace,x.home)-x.consHome)>1e-6||Math.abs(pts(x.pace,x.away)-x.consAway)>1e-6)throw Error("CONS parent parity failed");
 if(!Array.isArray(x.dcsMargins)||x.dcsMargins.length!==6||!x.dcsMargins.every(Number.isFinite))throw Error("DCS BASE/FORM/FACTORS/CONFERENCE/BAYES/FULL required");
 const add=(s,d)=>Object.fromEntries(keys.map(k=>[k,s[k]+(d?.[k]??0)])),baseM=x.consHome-x.consAway,baseT=x.consHome+x.consAway,delta=[];
 for(let s of scenarios()){let p=clamp(x.pace+(s.p??0),50,90),h=pts(p,add(add(x.home,s.both),s.j===0?s.changes:null))-x.consHome,a=pts(p,add(add(x.away,s.both),s.j===1?s.changes:null))-x.consAway;delta.push({name:s.name,h,a,m:h-a,t:h+a})}
 let rms=k=>Math.sqrt(delta.reduce((s,v)=>s+v[k]**2,0)/delta.length),bounds=k=>[Math.min(...delta.map(v=>v[k])),Math.max(...delta.map(v=>v[k]))],flip=delta.filter(v=>Math.sign(baseM+v.m)!==Math.sign(baseM)).length/delta.length,dr=Math.max(...x.dcsMargins)-Math.min(...x.dcsMargins),m=rms("m"),tR=rms("t");
 return {version:"MPI-1-v1",gameId:x.gameId,inputHash:x.inputHash,freeze:x.freeze,baselineMargin:baseM,baselineTotal:baseT,championMargin:x.champHome-x.champAway,championTotal:x.champHome+x.champAway,scenarioCount:delta.length,dcsRange:dr,marginRms:m,totalRms:tR,marginDeltaRange:bounds("m"),totalDeltaRange:bounds("t"),flipFraction:flip,homeStressFloor:x.consHome+bounds("h")[0],awayStressFloor:x.consAway+bounds("a")[0],winnerShadow:flip===0&&Math.sign(baseM)===Math.sign(x.champHome-x.champAway)&&baseM!==0?"NO_FLIP_ALIGNED":"STANDARD_OR_DISAGREE",marginShadow:dr<=3?(x.pace<=70?"LOW_RANGE_PACE":"LOW_RANGE"):"STANDARD",mpiMarginLow:m<=3.403355482249036,totalShadow:tR<=5.145439604799664?"MPI_LOW_RMS":"STANDARD",delta};
}

export {score,scenarios,pts};
