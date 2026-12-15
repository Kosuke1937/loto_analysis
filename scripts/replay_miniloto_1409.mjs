// Frozen reconstruction from docs/miniloto-1409.md, not the original 1409 selector.
import fs from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
export function generate1409(rows,t) {
  const hist=new Map();
  for(const r of rows){if(r[0]>=t)continue;if(hist.has(r[0]))throw Error("duplicate draw "+r[0]);hist.set(r[0],r);}
  for(let i=t-505;i<t;i++){const r=hist.get(i);if(!r)throw Error("missing draw "+i);const a=r.slice(2,7);if(a.length!==5||a.some((n,j)=>!Number.isInteger(n)||n<1||n>31||(j>0&&n<=a[j-1])))throw Error("bad numbers "+i);}
  const bonus=hist.get(t-1)[7];if(!Number.isInteger(bonus)||bonus<1||bonus>31||hist.get(t-1).slice(2,7).includes(bonus))throw Error("invalid previous bonus");
  const nums=i=>hist.get(i).slice(2,7);
  const comb=(a,k)=>{const out=[];function rec(j,b){if(b.length===k){out.push(b.join(","));return;}for(let i=j;i<=a.length-(k-b.length);i++)rec(i+1,[...b,a[i]]);}rec(0,[]);return out;};
  const flow=i=>{const f=Array(32).fill(4);const add=(a,g)=>{for(const n of a)if(n>=1&&n<=31&&f[n]===4)f[n]=g;};add(nums(i-1),0);add(nums(i-1).flatMap(n=>[n-1,n+1]),1);add(nums(i-2).flatMap(n=>[n-1,n,n+1]),2);add([3,4,5].flatMap(k=>nums(i-k)),3);return f;};
  const classify=(a,f)=>{const b=[0,0,0,0],q=[0,0,0,0,0];for(const n of a){b[n<10?0:n<20?1:n<30?2:3]++;q[f[n]]++;}const band=b.join("-"),fine=q.join("-"),coarse=[q[0],q[1]+q[2],q[3]].join("-");return{band,fine,coarse,cell:coarse+"|"+band,d:q[3]};};
  const count=(m,k)=>m.set(k,(m.get(k)||0)+1);
  const bm=new Map(),jm=new Map(),pm=new Map(),tm=new Map();
  for(let i=t-500;i<t;i++){const a=nums(i),c=classify(a,flow(i));count(bm,c.band);count(jm,c.cell);if(i>=t-300){for(const k of comb(a,2))count(pm,k);for(const k of comb(a,3))count(tm,k);}}
  const f=flow(t),cells=new Map(),layer=b=>b>=25?"A":b>=10?"B":b>=3?"C":"D";
  const lex=(a,b)=>{for(let i=0;i<5;i++){if(a[i]!==b[i])return a[i]-b[i];}return 0;};
  for(let a=1;a<=27;a++)for(let b=a+1;b<=28;b++)for(let c=b+1;c<=29;c++)for(let d=c+1;d<=30;d++)for(let e=d+1;e<=31;e++){
    const n=[a,b,c,d,e];if(n.includes(bonus))continue;
    const cl=classify(n,f),pairs=comb(n,2),triples=comb(n,3);
    const P=pairs.reduce((s,k)=>s+(pm.get(k)||0),0),T=triples.reduce((s,k)=>s+(tm.get(k)||0),0),bc=bm.get(cl.band)||0,j=jm.get(cl.cell)||0;
    const row={numbers:n,...cl,pairs,triples,P,T,b:bc,j,layer:layer(bc),sum:a+b+c+d+e,run3:n.some((v,i)=>i<3&&n[i+2]===v+2)};
    if(!cells.has(cl.cell))cells.set(cl.cell,[]);cells.get(cl.cell).push(row);
  }
  for(const a of cells.values())a.sort((x,y)=>y.T-x.T||(y.P+5*y.T)-(x.P+5*x.T)||lex(x.numbers,y.numbers));
  const nc=new Map(),pc=new Map(),tc=new Map(),bc=new Map(),cc=new Map(),fc=new Map(),used=new Set(),selected=[];
  const layers=["B","A","A","B","B","A","A","B","B","D"],roles=["main","main","main","main","main","main","1407","D-mix","D2-rescue","Tail/Rare"];
  const get=(m,k)=>m.get(k)||0;
  const allowed=x=>!used.has(x.cell)&&get(bc,x.band)<2&&get(cc,x.coarse)<3&&get(fc,x.fine)<2&&x.numbers.every(n=>get(nc,n)<4)&&x.pairs.every(k=>get(pc,k)<2)&&x.triples.every(k=>get(tc,k)<1)&&nc.size+x.numbers.filter(n=>!nc.has(n)).length<=24;
  function score(x,i){const {T,P,j,b,d,sum,run3}=x,L=Math.log1p;let s=i<6?0.28*T+0.025*P+1.9*L(j)+0.32*L(b):i===6?0.19*T+0.015*P+2.3*L(j)+0.35*L(b):i===7?0.31*T+0.012*P+0.35*L(j)+1.2*Number(d>0):i===8?0.31*T+0.009*P+0.25*L(j)+1.8*Number(d>=2):0.41*T+0.012*P-0.5*L(j)+1.4*Number(b===0);const n=x.numbers.filter(n=>!nc.has(n)).length,u=nc.size;s+=n*(i<4?0.12:i<7?(u<20?0.35:-0.75):(u<22?0.60:-1.05));return s-0.01*Math.abs(sum-82)-0.2*Number(run3);}
  for(let i=0;i<10;i++){const reps=[];for(const a of cells.values()){if(a[0].layer!==layers[i])continue;const x=a.slice(0,150).find(allowed);if(x)reps.push({...x,score:score(x,i)});}
    reps.sort((x,y)=>y.score-x.score||x.j-y.j||y.T-x.T||lex(x.numbers,y.numbers));if(!reps.length)throw Error("no candidate for ticket "+(i+1));const x=reps[0];used.add(x.cell);count(bc,x.band);count(cc,x.coarse);count(fc,x.fine);for(const n of x.numbers)count(nc,n);for(const k of x.pairs)count(pc,k);for(const k of x.triples)count(tc,k);const {pairs,triples,...rest}=x;selected.push({ticket:i+1,role:roles[i],...rest});}
  const groups=Object.fromEntries(["A","B","C","D","O"].map((g,i)=>[g,Array.from({length:31},(_,k)=>k+1).filter(n=>f[n]===i)]));
  return {model:"1409-Reconstructed-1415-spec",draw:t,history_start:t-505,history_end:t-1,previous_bonus:bonus,groups,tickets:selected,union:[...nc.keys()].sort((a,b)=>a-b),max_number:Math.max(...nc.values()),max_pair:Math.max(...pc.values()),max_triple:Math.max(...tc.values()),flow_coverage:Object.fromEntries(Object.entries(groups).map(([g,a])=>[g,{covered:a.filter(n=>nc.has(n)).length,total:a.length}]))};
}

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
export function loadHistory(){const dir=path.join(root,"data");return fs.readdirSync(dir).filter(x=>/^miniloto-chunk-\d+\.js$/.test(x)).sort().flatMap(x=>{const s=fs.readFileSync(path.join(dir,x),"utf8"),m=s.match(/\.push\((\[\[.*\]\])\);/s);if(!m)throw Error("invalid chunk "+x);return JSON.parse(m[1]);});}
const expected=[[3,4,16,27,31],[1,9,11,22,29],[1,10,12,27,31],[1,3,11,20,31],[3,7,9,14,21],[2,8,14,25,28],[9,10,12,21,29],[13,15,16,26,27],[6,8,21,27,29],[10,11,13,14,31]];
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){const arg=process.argv[2];if(!arg)throw Error("Usage: node scripts/replay_miniloto_1409.mjs --self-test | DRAW");const out=generate1409(loadHistory(),arg==="--self-test"?1416:Number(arg));if(arg==="--self-test"){if(JSON.stringify(out.tickets.map(x=>x.numbers))!==JSON.stringify(expected))throw Error("1416 regression failed");console.log("PASS: 1416 all 10 tickets in original order (reconstruction fixture, not a predraw result)");}else{console.log(JSON.stringify(out,null,2));}}
