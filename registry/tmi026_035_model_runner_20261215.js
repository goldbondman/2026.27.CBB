// Replay from pinned feature files; invoke run().
async function run(){
const repo="goldbondman/2026.27.CBB",branch="research/roi6-shadow-persistence-20261214",pin="b3b7f91621a50dbc3e1d4a2e40beaafe19248b59";
const fs=await Promise.all([2023,2024,2025].map(s=>tools.mcp__GitHub__fetch_file({repository_full_name:repo,ref:pin,path:`registry/tmi026_035_features_${s}.csv`,start_line:1,end_line:7000})));
let rows=[];
for(const f of fs){let a=f.result.content.trim().split("\n"),h=a[0].split(",");for(const l of a.slice(1)){let v=l.split(","),g={};for(let i=0;i<h.length;i++)g[h[i]]=i<2||i===3?v[i]:+v[i];rows.push(g)}}
if(rows.length!==11334)throw Error("wrong count");
let tr=rows.filter(g=>g.season===2023),dev=rows.filter(g=>g.season===2024),te=rows.filter(g=>g.season===2025&&g.date>="2025-01-15"),all=tr.concat(dev);
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length,clip=(v,a,b)=>Math.max(a,Math.min(b,v)),sh=(n,k)=>n?n/(n+k):0,actual=g=>g.actualH-g.actualA,off=g=>g.champMargin,yt=g=>+(g.actualH>g.actualA),sig=x=>1/(1+Math.exp(-clip(x,-35,35))),logit=p=>Math.log(clip(p,1e-6,1-1e-6)/(1-clip(p,1e-6,1-1e-6))),po=g=>logit(g.champP);
function solve(A,b){let n=b.length,a=A.map((r,i)=>r.concat(b[i]));for(let k=0;k<n;k++){let j=k;for(let l=k+1;l<n;l++)if(Math.abs(a[l][k])>Math.abs(a[j][k]))j=l;[a[k],a[j]]=[a[j],a[k]];let d=a[k][k];if(Math.abs(d)<1e-14)throw Error("singular");for(let l=k;l<=n;l++)a[k][l]/=d;for(let i=0;i<n;i++){if(i===k)continue;let q=a[i][k];for(let l=k;l<=n;l++)a[i][l]-=q*a[k][l]}}return a.map(r=>r[n])}
function fit(rr,xf,target,offset,log=false,lam=.1){let X=rr.map(xf),Y=rr.map(target),O=rr.map(offset),d=X[0].length,N=X.length,scale=Array.from({length:d},(_,i)=>Math.sqrt(mean(X.map(x=>x[i]**2)))||1);X=X.map(x=>x.map((v,i)=>v/scale[i]));let w=Array(d).fill(0);for(let it=0;it<(log?10:1);it++){let A=Array.from({length:d},()=>Array(d).fill(0)),b=Array(d).fill(0);for(let k=0;k<N;k++){let x=X[k],p=O[k];for(let i=0;i<d;i++)p+=w[i]*x[i];if(log)p=sig(p);let e=Y[k]-p,v=log?Math.max(.000001,p*(1-p)):1;for(let i=0;i<d;i++){b[i]+=x[i]*e;for(let j=0;j<=i;j++)A[i][j]+=x[i]*x[j]*v}}for(let i=0;i<d;i++){A[i][i]+=N*lam;b[i]-=N*lam*w[i];for(let j=0;j<i;j++)A[j][i]=A[i][j]}let delta=solve(A,b);w=w.map((v,i)=>v+delta[i]);if(Math.max(...delta.map(Math.abs))<1e-7)break}return w.map((v,i)=>v/scale[i])}
const apply=(g,f,w,o)=>{let x=f(g);return o(g)+w.reduce((s,v,i)=>s+v*x[i],0)};
function ms(r,p){let e=r.map(g=>p(g)-actual(g));return {n:r.length,mae:mean(e.map(Math.abs)),rmse:Math.sqrt(mean(e.map(v=>v*v))),wins:r.filter(g=>Math.sign(p(g))===Math.sign(actual(g))).length,bias:mean(r.map(g=>(Math.sign(off(g))||1)*(p(g)-actual(g))))}}
function ps(r,p){return {n:r.length,brier:mean(r.map(g=>(p(g)-yt(g))**2)),logloss:mean(r.map(g=>-Math.log(clip(yt(g)?p(g):1-p(g),1e-8,1)))),wins:r.filter(g=>(p(g)>=.5)===(g.actualH>g.actualA)).length}}
const x=g=>[g.dm*sh(g.n,4),g.oo*sh(g.n,4),g.dd*sh(g.n,4),g.opp*sh(g.n,4),g.hop*sh(g.ess,4)];
const close=r=>r.filter(g=>Math.abs(off(g))<5),large=r=>r.filter(g=>Math.abs(off(g))>=15);
let cfg=[["cal",g=>[off(g)]],["direct",g=>[g.dm]],["shrink",g=>[g.dm*sh(g.n,4)]],["offdef",g=>[g.oo*sh(g.n,4),g.dd*sh(g.n,4)]],["ensemble",x],["cal+ensemble",g=>[off(g),...x(g)]]];
let margins=[];for(let [name,f] of cfg){let dw=fit(tr,f,actual,off),w=fit(all,f,actual,off),p=g=>apply(g,f,w,off);margins.push({name,w,dev:ms(dev,g=>apply(g,f,dw,off)),test:ms(te,p),close:ms(close(te),p),large:ms(large(te),p)})}
let grid=[];for(let k of [0,1,4,16,64]){let f=g=>[g.dm*sh(g.n,k)],w=fit(tr,f,actual,off),pw=fit(tr,f,yt,po,true,.03);grid.push({k,w,pw,margin:ms(dev,g=>apply(g,f,w,off)),winner:ps(dev,g=>sig(apply(g,f,pw,po)))})}
let km=grid.reduce((a,b)=>a.margin.rmse<b.margin.rmse?a:b).k,kp=grid.reduce((a,b)=>a.winner.logloss<b.winner.logloss?a:b).k;
let pcfg=[["calibration",g=>[1,po(g)]],["direct",g=>[1,po(g),g.dm*sh(g.n,kp)]],["ensemble",g=>[1,po(g),...x(g)]],["ensemble+fourfactors",g=>[1,po(g),...x(g),g.ff3,g.ff7,g.ff11,g.ff15]]],pg=[];
for(let [name,f] of pcfg)for(let lam of [.01,.05,.2]){let w=fit(close(tr),f,yt,po,true,lam);pg.push({name,lam,dev:ps(close(dev),g=>sig(apply(g,f,w,po)))})}
let pb=pg.reduce((a,b)=>a.dev.logloss<b.dev.logloss?a:b),pf=pcfg.find(a=>a[0]===pb.name)[1],pw=fit(close(all),pf,yt,po,true,pb.lam),pp=g=>sig(apply(g,pf,pw,po)),tc=close(te),pcf=pcfg[0][1],pcw=fit(close(all),pcf,yt,po,true,.05);
let flips=tc.filter(g=>(pp(g)>=.5)!==(g.champP>=.5));
let closeStats={base:ps(tc,g=>g.champP),cal:ps(tc,g=>sig(apply(g,pcf,pcw,po))),selected:{...pb,w:pw,test:ps(tc,pp)},flips:flips.length,fixes:flips.filter(g=>(pp(g)>=.5)===(g.actualH>g.actualA)).length,grid:pg};
let fcfg=[["cal",g=>[off(g)]],["signedOpp",g=>[off(g),Math.max(0,g.opp*Math.sign(off(g)))*Math.sign(off(g))*sh(g.n,4),Math.min(0,g.opp*Math.sign(off(g)))*Math.sign(off(g))*sh(g.n,4)]],["full",g=>[off(g),...x(g)]]],fg=[];
for(let [name,f] of fcfg){let w=fit(large(tr),f,actual,off);fg.push({name,dev:ms(large(dev),g=>apply(g,f,w,off))})}
let fb=fg.reduce((a,b)=>a.dev.rmse<b.dev.rmse?a:b),ff=fcfg.find(a=>a[0]===fb.name)[1],fw=fit(large(all),ff,actual,off),fp=g=>apply(g,ff,fw,off),lt=large(te);
let fav={base:ms(lt,off),selected:{...fb,w:fw,test:ms(lt,fp)},grid:fg,expansion:lt.filter(g=>Math.abs(fp(g))>Math.abs(off(g))).length,compression:lt.filter(g=>Math.abs(fp(g))<Math.abs(off(g))).length};
let best=margins.reduce((a,b)=>a.dev.rmse<b.dev.rmse?a:b),mf=cfg.find(a=>a[0]===best.name)[1],mp=g=>apply(g,mf,best.w,off);
let base={all:ms(te,off),close:ms(tc,off),large:ms(lt,off),pwin:ps(te,g=>g.champP)};
function boot(rr,loss,n=1000){let m=new Map();for(let g of rr){let a=m.get(g.date)||[0,0];a[0]+=loss(g);a[1]++;m.set(g.date,a)}let a=[...m.values()],z=20261215,random=()=>{z=(Math.imul(z,1664525)+1013904223)>>>0;return z/4294967296},v=[];for(let i=0;i<n;i++){let s=0,c=0;for(let j=0;j<a.length;j++){let e=a[Math.floor(random()*a.length)];s+=e[0];c+=e[1]}v.push(s/c)}v.sort((a,b)=>a-b);return {blocks:a.length,lo:v[Math.floor(n*.025)],hi:v[Math.floor(n*.975)]}}
let result={counts:{train:tr.length,dev:dev.length,test:te.length,close:tc.length,large:lt.length},base,margins,selectedMargin:best.name,grid,km,kp,closeStats,fav,bootstrap:{margin:boot(te,g=>Math.abs(mp(g)-actual(g))-Math.abs(off(g)-actual(g))),closeBrier:boot(tc,g=>(pp(g)-yt(g))**2-(g.champP-yt(g))**2)}};
let pred="champ_id,espn_id,date,actual_home,actual_away,champ_margin,champ_pwin,selected_margin,selected_close_pwin,n,paths,ess\n"+te.map(g=>[g.id,g.espn,g.date,g.actualH,g.actualA,g.champMargin,g.champP,mp(g).toFixed(6),Math.abs(off(g))<5?pp(g).toFixed(6):"",g.n,g.paths,g.ess].join(",")).join("\n");
let p=await tools.mcp__GitHub__create_file({repository_full_name:repo,branch,path:"registry/tmi026_035_paired_forecasts_20261215.csv",content:pred,message:"Freeze champion-paired TMI forecasts before market evaluation"});
let code=await tools.mcp__GitHub__create_file({repository_full_name:repo,branch,path:"registry/tmi026_035_model_runner_20261215.js",content:"// Replay from pinned feature files; invoke run().\n"+run.toString()+"\n",message:"Save TMI champion comparison runner"});
let r=await tools.mcp__GitHub__create_file({repository_full_name:repo,branch,path:"registry/tmi026_035_margin_winner_20261215.json",content:JSON.stringify({...result,production_weight:0,champion_source_commit:"77749fac1ecedcd2dc487debff75b70ddc403553",forecastCommit:p.result?.commit_sha,runnerCommit:code.result?.commit_sha,limitations:"Archive replay not regeneration; rounded 6 decimals; normalized name/date/score join; 2025 reused; no market inputs."},null,2),message:"Save TMI champion comparison and close-game results"});
return {...result,commits:{pred:p.result?.commit_sha,code:code.result?.commit_sha,report:r.result?.commit_sha}}
}
