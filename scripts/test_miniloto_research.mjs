import assert from 'node:assert/strict';
import {generate1409,loadHistory} from './replay_miniloto_1409.mjs';
const rows=loadHistory(), t=1410, before=generate1409(rows,t), future=rows.map(r=>r[0]>=t?[r[0],'2099/01/01',1,2,3,4,5,6]:r);
assert.deepEqual(generate1409(future,t),before,'future data must not influence prediction');
assert.throws(()=>generate1409(rows.filter(r=>r[0]!==t-100),t),/missing draw/);
assert.throws(()=>generate1409([...rows,rows.find(r=>r[0]===t-10)],t),/duplicate draw/);
assert.equal(before.tickets.length,10);assert.equal(new Set(before.tickets.map(x=>x.numbers.join(','))).size,10);
assert.ok(before.max_number<=4&&before.max_pair<=2&&before.max_triple<=1&&before.union.length<=24);
console.log('PASS: future isolation, missing/duplicate input, 10 unique tickets and portfolio limits');

