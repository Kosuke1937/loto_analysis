// Generate an independent causal residual temporal convolution benchmark from
// the same evaluation harness as LSTM. The generated script is reproducible.
const fs=require('fs');let src=fs.readFileSync('scripts/lstm_committee_200.mjs','utf8');
const start=src.indexOf('const H=8,'),end=src.indexOf('function pool(t,p)');if(start<0||end<0)throw Error('harness markers changed');
const architecture=`const H=8,L=5,lr=.01;let seed=20261216;
function rnd(){seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return(seed>>>0)/4294967296}
const E=Array.from({length:H},()=>Float64Array.from({length:32},()=> (rnd()-.5)*.12));
const W=Array.from({length:H},()=>Array.from({length:2},()=>Float64Array.from({length:H},()=> (rnd()-.5)*.12)));
const V=Array.from({length:31},()=>Float64Array.from({length:H+1},(_,i)=>i===H?-1.65:(rnd()-.5)*.12));
const sig=x=>1/(1+Math.exp(-Math.max(-30,Math.min(30,x))));
function forward(t){let xs=[],h0=[],h1=[];for(let k=L;k>=1;k--){let ns=hist.get(t-k);if(!ns)throw Error('missing '+(t-k));let x=new Float64Array(32);for(let n of ns)x[n-1]=1;x[31]=1;xs.push(x);h0.push(Float64Array.from(E,w=>Math.tanh(w.reduce((s,v,i)=>s+v*x[i],0))))}for(let k=0;k<L;k++){let h=new Float64Array(H);for(let j=0;j<H;j++){let z=h0[k][j];for(let lag=0;lag<2;lag++)if(k>=lag)for(let q=0;q<H;q++)z+=W[j][lag][q]*h0[k-lag][q];h[j]=Math.tanh(z)}h1.push(h)}let h=h1[L-1],p=V.map(w=>{let z=w[H];for(let j=0;j<H;j++)z+=w[j]*h[j];return sig(z)});return{xs,h0,h1,h,p}}
function train(out,actual){let dh=new Float64Array(H),dv=V.map(()=>new Float64Array(H+1));for(let n=0;n<31;n++){let e=out.p[n]-(actual.includes(n+1)?1:0);for(let j=0;j<H;j++){dv[n][j]=e*out.h[j];dh[j]+=e*V[n][j]}dv[n][H]=e}let dh0=Array.from({length:L},()=>new Float64Array(H)),dw=W.map(a=>a.map(()=>new Float64Array(H)));for(let j=0;j<H;j++){let dz=dh[j]*(1-out.h[j]*out.h[j]);dh0[L-1][j]+=dz;for(let lag=0;lag<2;lag++)for(let q=0;q<H;q++){dw[j][lag][q]+=dz*out.h0[L-1-lag][q];dh0[L-1-lag][q]+=dz*W[j][lag][q]}}let de=E.map(()=>new Float64Array(32));for(let k=0;k<L;k++)for(let j=0;j<H;j++){let v=dh0[k][j]*(1-out.h0[k][j]**2);for(let i=0;i<32;i++)de[j][i]+=v*out.xs[k][i]}for(let j=0;j<H;j++){for(let i=0;i<32;i++)E[j][i]-=lr*Math.max(-3,Math.min(3,de[j][i]));for(let lag=0;lag<2;lag++)for(let q=0;q<H;q++)W[j][lag][q]-=lr*Math.max(-3,Math.min(3,dw[j][lag][q]))}for(let n=0;n<31;n++)for(let j=0;j<=H;j++)V[n][j]-=lr*Math.max(-3,Math.min(3,dv[n][j]))}
`;
src=src.slice(0,start)+architecture+src.slice(end);src=src.replaceAll("'lstm'","'resnet'").replaceAll('.lstm','.resnet').replaceAll('lstm:', 'resnet:').replaceAll('lstm_better','resnet_better').replaceAll('LSTM','causal residual temporal CNN').replaceAll('lstm-committee-200-exploratory','resnet-committee-200-exploratory');
fs.writeFileSync('scripts/resnet_committee_200.mjs',src);
