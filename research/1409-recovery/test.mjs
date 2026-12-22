import assert from "node:assert/strict";
import {generate1409 as frozen,loadHistory} from "../../scripts/replay_miniloto_1409.mjs";
import {generate1409 as audited,audit} from "./audited.mjs";
const rows=loadHistory(), picks=x=>x.tickets.map(t=>t.numbers);
for(const draw of [1409,1416,1418]){
  const a=frozen(rows,draw),b=audited(rows,draw);
  assert.deepEqual(picks(a),picks(b));
  assert.deepEqual(a.tickets.map(t=>t.score),b.tickets.map(t=>t.score));
  assert.deepEqual(a.flow_coverage,b.flow_coverage);
  assert.equal(new Set(picks(b).map(x=>x.join(","))).size,10);
  assert.ok(b.max_number<=4&&b.max_pair<=2&&b.max_triple<=1);
  assert.ok(b.trace.every(t=>t.cells.filter(c=>c.rep?.selection_rank===1).length===1));
  if(draw===1416)assert.deepEqual(audit(b).failures,["coverage_D"]);
  console.log("PASS frozen parity / audit",draw);
}
const x=audited(rows.filter(r=>r[0]<1416),1416);
const y=audited([...rows,[9999,"fake",1,2,3,4,5,6]],1416);
assert.deepEqual(x,y);
assert.throws(()=>audited(rows.filter(r=>r[0]!==1415),1416),/missing draw/);
assert.throws(()=>audited([...rows,rows.find(r=>r[0]===1415)],1416),/duplicate draw/);
console.log("PASS future-row immunity, missing and duplicate history");
