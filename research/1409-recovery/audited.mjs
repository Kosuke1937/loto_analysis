// Audited research copy of frozen reconstruction; no change to the original file.
import fs from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
import crypto from "node:crypto";
const config=JSON.parse(fs.readFileSync(new URL("./config.json",import.meta.url),"utf8"));
export function generate1409(rows,t) {
  const {history:hw,limits,layer_cutoffs,weights,new_number:nn}=config;
  const trace=[];
  const hist=new Map();
  for(const r of rows){if(r[0]>=t)continue;if(hist.has(r[0]))throw Error("duplicate draw "+r[0]);hist.set(r[0],r);}
  for(let i=t-hw.shape-hw.flow_lookback;i<t;i++){const r=hist.get(i);if(!r)throw Error("missing draw "+i);const a=r.slice(2,7);if(a.length!==5||a.some((n,j)=>!Number.isInteger(n)||n<1||n>31||(j>0&&n<=a[j-1])))throw Error("bad numbers "+i);}
  const bonus=hist.get(t-1)[7];if(!Number.isInteger(bonus)||bonus<1||bonus>31||hist.get(t-1).slice(2,7).includes(bonus))throw Error("invalid previous bonus");
  const nums=i=>hist.get(i).slice(2,7);
  const comb=(a,k)=>{const out=[];function rec(j,b){if(b.length===k){out.push(b.join(","));return;}for(let i=j;i<=a.length-(k-b.length);i++)rec(i+1,[...b,a[i]]);}rec(0,[]);return out;};
  const flow=i=>{const f=Array(32).fill(4);const add=(a,g)=>{for(const n of a)if(n>=1&&n<=31&&f[n]===4)f[n]=g;};add(nums(i-1),0);add(nums(i-1).flatMap(n=>[n-1,n+1]),1);add(nums(i-2).flatMap(n=>[n-1,n,n+1]),2);add([3,4,5].flatMap(k=>nums(i-k)),3);return f;};
  const classify=(a,f)=>{const b=[0,0,0,0],q=[0,0,0,0,0];for(const n of a){b[n<10?0:n<20?1:n<30?2:3]++;q[f[n]]++;}const band=b.join("-"),fine=q.join("-"),coarse=[q[0],q[1]+q[2],q[3]].join("-");return{band,fine,coarse,cell:coarse+"|"+band,d:q[3]};};
  const count=(m,k)=>m.set(k,(m.get(k)||0)+1);
  const bm=new Map(),jm=new Map(),pm=new Map(),tm=new Map();
  for(let i=t-hw.shape;i<t;i++){const a=nums(i),c=classify(a,flow(i));count(bm,c.band);count(jm,c.cell);if(i>=t-hw.cooccurrence){for(const k of comb(a,2))count(pm,k);for(const k of comb(a,3))count(tm,k);}}
  const f=flow(t),cells=new Map(),layer=b=>b>=layer_cutoffs[0]?"A":b>=layer_cutoffs[1]?"B":b>=layer_cutoffs[2]?"C":"D";
  const lex=(a,b)=>{for(let i=0;i<5;i++){if(a[i]!==b[i])return a[i]-b[i];}return 0;};
  for(let a=1;a<=27;a++)for(let b=a+1;b<=28;b++)for(let c=b+1;c<=29;c++)for(let d=c+1;d<=30;d++)for(let e=d+1;e<=31;e++){
    const n=[a,b,c,d,e];if(config.previous_bonus_excluded&&n.includes(bonus))continue;
    const cl=classify(n,f),pairs=comb(n,2),triples=comb(n,3);
    const P=pairs.reduce((s,k)=>s+(pm.get(k)||0),0),T=triples.reduce((s,k)=>s+(tm.get(k)||0),0),bc=bm.get(cl.band)||0,j=jm.get(cl.cell)||0;
    const row={numbers:n,...cl,pairs,triples,P,T,b:bc,j,layer:layer(bc),sum:a+b+c+d+e,run3:n.some((v,i)=>i<3&&n[i+2]===v+2)};
    if(!cells.has(cl.cell))cells.set(cl.cell,[]);cells.get(cl.cell).push(row);
  }
  for(const a of cells.values())a.sort((x,y)=>y.T-x.T||(y.P+5*y.T)-(x.P+5*x.T)||lex(x.numbers,y.numbers));
  const nc=new Map(),pc=new Map(),tc=new Map(),bc=new Map(),cc=new Map(),fc=new Map(),used=new Set(),selected=[];
  const {layers,roles}=config;
  const get=(m,k)=>m.get(k)||0;
  const reject=x=>{
    const r=[];
    if(used.has(x.cell))r.push("cell_cap");
    if(get(bc,x.band)>=limits.band)r.push("band_cap");
    if(get(cc,x.coarse)>=limits.coarse)r.push("coarse_cap");
    if(get(fc,x.fine)>=limits.fine)r.push("fine_cap");
    if(x.numbers.some(n=>get(nc,n)>=limits.number))r.push("number_cap");
    if(x.pairs.some(k=>get(pc,k)>=limits.pair))r.push("pair_cap");
    if(x.triples.some(k=>get(tc,k)>=limits.triple))r.push("triple_cap");
    if(nc.size+x.numbers.filter(n=>!nc.has(n)).length>limits.union)r.push("union_cap");
    return r;
  };
  function score(x,i){
    const {T,P,j,b,d,sum,run3}=x,L=Math.log1p,w=weights[i<6?0:i-5];
    // Preserve original evaluation order including addition of zero terms.
    let s=i<7?w.T*T+w.P*P+w.logJ*L(j)+w.logB*L(b):
      i===7?w.T*T+w.P*P+w.logJ*L(j)+w.dPositive*Number(d>0):
      i===8?w.T*T+w.P*P+w.logJ*L(j)+w.dTwo*Number(d>=2):
      w.T*T+w.P*P+w.logJ*L(j)+w.bandZero*Number(b===0);
    const n=x.numbers.filter(n=>!nc.has(n)).length,u=nc.size;
    const extra=n*(i<4?nn.first4:i<7?(u<nn.middle_threshold?nn.middle_low:nn.middle_high):(u<nn.last_threshold?nn.last_low:nn.last_high));
    const sumPenalty=config.sum_penalty*Math.abs(sum-config.sum_center),runPenalty=config.run3_penalty*Number(run3);
    s+=extra;
    return {score:s-sumPenalty-runPenalty,components:{base:s-extra,new_numbers:n,union_before:u,new_number_bonus:extra,sum_penalty:sumPenalty,run3_penalty:runPenalty}};
  }
  for(let i=0;i<10;i++){
    const reps=[],cellTrace=[];
    for(const [cell,a] of cells){
      if(a[0].layer!==layers[i]){cellTrace.push({cell,layer:a[0].layer,size:a.length,status:"layer_mismatch"});continue;}
      const rejected={};let x=null,rank=0,firstRejected=null;
      for(const candidate of a.slice(0,config.cell_top_k)){
        rank++;const why=reject(candidate);
        if(!why.length){x=candidate;break;}
        if(!firstRejected)firstRejected={numbers:candidate.numbers,rank,reasons:why};
        for(const reason of why)rejected[reason]=(rejected[reason]||0)+1;
      }
      const info={cell,layer:a[0].layer,size:a.length,scanned:rank,rejected,firstRejected,status:x?"representative":"no_eligible_in_top_k"};
      if(x){const y={...x,...score(x,i),rank};reps.push(y);info.rep={numbers:y.numbers,rank,P:y.P,T:y.T,j:y.j,b:y.b,score:y.score,components:y.components};}
      cellTrace.push(info);
    }
    reps.sort((x,y)=>y.score-x.score||x.j-y.j||y.T-x.T||lex(x.numbers,y.numbers));
    if(!reps.length)throw Error("no candidate for ticket "+(i+1));
    const x=reps[0];const ranks=new Map(reps.map((r,k)=>[r.cell,k+1]));
    for(const c of cellTrace)if(c.rep)c.rep.selection_rank=ranks.get(c.cell);
    trace.push({ticket:i+1,role:roles[i],required_layer:layers[i],selected:x.numbers,selected_cell:x.cell,representatives:reps.length,runner_up:reps[1]?{numbers:reps[1].numbers,score:reps[1].score,cell:reps[1].cell,margin:x.score-reps[1].score}:null,cells:cellTrace});
    used.add(x.cell);count(bc,x.band);count(cc,x.coarse);count(fc,x.fine);for(const n of x.numbers)count(nc,n);for(const k of x.pairs)count(pc,k);for(const k of x.triples)count(tc,k);const {pairs,triples,...rest}=x;selected.push({ticket:i+1,role:roles[i],...rest});
  }
  const groups=Object.fromEntries(["A","B","C","D","O"].map((g,i)=>[g,Array.from({length:31},(_,k)=>k+1).filter(n=>f[n]===i)]));
  return {model:config.model_id,trace,history_sha256:crypto.createHash("sha256").update(JSON.stringify([...hist.values()].filter(r=>r[0]>=t-hw.shape-hw.flow_lookback).sort((a,b)=>a[0]-b[0]))).digest("hex"),draw:t,history_start:t-hw.shape-hw.flow_lookback,history_end:t-1,previous_bonus:bonus,groups,tickets:selected,union:[...nc.keys()].sort((a,b)=>a-b),max_number:Math.max(...nc.values()),max_pair:Math.max(...pc.values()),max_triple:Math.max(...tc.values()),flow_coverage:Object.fromEntries(Object.entries(groups).map(([g,a])=>[g,{covered:a.filter(n=>nc.has(n)).length,total:a.length}]))};
}

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"../..");
export function loadHistory(){const dir=path.join(root,"data");return fs.readdirSync(dir).filter(x=>/^miniloto-chunk-\d+\.js$/.test(x)).sort().flatMap(x=>{const s=fs.readFileSync(path.join(dir,x),"utf8"),m=s.match(/\.push\((\[\[.*\]\])\);/s);if(!m)throw Error("invalid chunk "+x);return JSON.parse(m[1]);});}
export function audit(out){
  const a=config.template_audit, failures=[];
  for(const [g,v] of Object.entries(out.flow_coverage))if(v.total&&v.covered/v.total<a.coverage[g])failures.push("coverage_"+g);
  if(out.union.length<a.union_min||out.union.length>a.union_max)failures.push("union");
  for(const k of ["number","pair","triple"])if(out["max_"+k]>a[k])failures.push(k+"_cap");
  const run3=out.tickets.filter(x=>x.run3).length;
  if(run3>a.run3)failures.push("run3");
  // Frozen reconstruction has not recovered the original selector; never endorse for purchase.
  return {numeric_status:failures.length?"NG":"OK",failures,run3,novel_cells:out.tickets.filter(x=>!x.j).length,original_selector:"unrecovered",approved:false};
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const t=Number(process.argv[2]);if(!Number.isInteger(t))throw Error("Usage: node research/1409-recovery/audited.mjs DRAW");
  const out=generate1409(loadHistory(),t);console.log(JSON.stringify({...out,audit:audit(out)},null,2));
}
