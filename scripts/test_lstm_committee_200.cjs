const fs=require('fs'),os=require('os'),path=require('path'),cp=require('child_process'),assert=require('assert');
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'loto-lstm-'));
try{
for(const d of ['data','research','scripts'])fs.mkdirSync(path.join(tmp,d));
for(const f of fs.readdirSync('data').filter(x=>/^miniloto-chunk-\d+\.js$/.test(x)))fs.copyFileSync(path.join('data',f),path.join(tmp,'data',f));
for(const f of ['lstm_committee_200.mjs','resnet_committee_200.mjs','lstm_committee_reassembly.mjs','replay_miniloto_1409.mjs'])fs.copyFileSync(path.join('scripts',f),path.join(tmp,'scripts',f));
for(const f of ['committee-archived-1200-1399-input.json','committee-isolated-last300-predictions.json'])fs.copyFileSync(path.join('research',f),path.join(tmp,'research',f));
function run(f){let x=cp.spawnSync(process.execPath,[f],{cwd:tmp,encoding:'utf8'});if(x.status!==0)throw Error(x.stderr)}
run('scripts/lstm_committee_200.mjs');run('scripts/resnet_committee_200.mjs');run('scripts/lstm_committee_reassembly.mjs');
let a=JSON.parse(fs.readFileSync(path.join(tmp,'research/lstm-committee-200-exploratory.json'))),b=JSON.parse(fs.readFileSync(path.join(tmp,'research/lstm-committee-reassembly-200.json')));
let res=JSON.parse(fs.readFileSync(path.join(tmp,'research/resnet-committee-200-exploratory.json')));assert.deepStrictEqual(a.totals.committee,res.totals.committee);
assert.strictEqual(a.predictions.length,200);assert.deepStrictEqual(a.totals.committee,b.totals.committee);
for(const row of b.results)for(const m of ['lstm','hybrid','random']){let ts=row.methods[m].tickets;assert.strictEqual(ts.length,10);let counts=Array(32).fill(0);for(let i=0;i<10;i++){assert.strictEqual(new Set(ts[i]).size,5);for(const n of ts[i]){assert(n>=1&&n<=31);counts[n]++}for(let j=0;j<i;j++)assert(ts[i].filter(n=>ts[j].includes(n)).length<=2)}assert(Math.max(...counts)<=4)}
// Alter the target and all later draw values; its own prediction must be identical.
let file=fs.readdirSync(path.join(tmp,'data')).find(f=>{let s=fs.readFileSync(path.join(tmp,'data',f),'utf8');return s.includes('[1390,')});assert(file);let fp=path.join(tmp,'data',file),s=fs.readFileSync(fp,'utf8'),m=s.match(/\.push\((\[\[.*\]\])\);/s);let data=JSON.parse(m[1]);for(const r of data)if(r[0]>=1390)r.splice(2,5,1,2,3,4,5);fs.writeFileSync(fp,s.replace(m[1],JSON.stringify(data)));
// Only the LSTM is run here: archived committee winner consistency deliberately guards altered targets.
// Restore archived winner values while checking that earlier model predictions remain identical.
const archivePath=path.join(tmp,'research/committee-archived-1200-1399-input.json');let ar=JSON.parse(fs.readFileSync(archivePath));for(const r of ar.rows)if(r.draw>=1390)r.winner=[1,2,3,4,5];fs.writeFileSync(archivePath,JSON.stringify(ar));
run('scripts/lstm_committee_200.mjs');run('scripts/resnet_committee_200.mjs');let altered=JSON.parse(fs.readFileSync(path.join(tmp,'research/lstm-committee-200-exploratory.json'))),alteredRes=JSON.parse(fs.readFileSync(path.join(tmp,'research/resnet-committee-200-exploratory.json')));for(let i=0;i<a.predictions.length;i++)if(a.predictions[i].draw<=1390){assert.deepStrictEqual(a.predictions[i].methods.lstm.tickets,altered.predictions[i].methods.lstm.tickets);assert.deepStrictEqual(res.predictions[i].methods.resnet.tickets,alteredRes.predictions[i].methods.resnet.tickets)}
console.log('PASS: LSTM and residual CNN reproducible, 10 valid diverse tickets, no future leakage through target 1390');
}finally{const root=fs.realpathSync(os.tmpdir()),resolved=fs.realpathSync(tmp);if(path.dirname(resolved)!==root||!path.basename(resolved).startsWith('loto-lstm-'))throw Error('unsafe temporary path');fs.rmSync(resolved,{recursive:true,force:true})}
