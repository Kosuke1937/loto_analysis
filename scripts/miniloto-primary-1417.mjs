import fs from 'node:fs';import {loadHistory,generate1409} from './replay_miniloto_1409.mjs';
const x=JSON.parse(fs.readFileSync('data/miniloto-1416-verified.json','utf8'));if(x.draw!==1416||x.main.join(',')!=='11,13,17,25,26'||x.bonus!==20)throw Error('invalid 1416 supplement');
const rows=loadHistory().filter(r=>r[0]<1416);rows.push([x.draw,x.date,...x.main,x.bonus]);const p=generate1409(rows,1417);
fs.writeFileSync('research/miniloto-1417-primary-replay.json',JSON.stringify({target:1417,history_end:1416,generated_utc:new Date().toISOString(),source_1416:x.source,model:p.model,tickets:p.tickets},null,2));
console.log(JSON.stringify(p.tickets.map(t=>t.numbers)));
