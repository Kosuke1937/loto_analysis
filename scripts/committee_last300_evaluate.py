import json,pathlib,re,itertools,collections
root=pathlib.Path(__file__).resolve().parents[1]
p=json.loads((root/'research'/'committee-isolated-last300-predictions.json').read_text(encoding='utf8'))
rows=[]
for f in sorted((root/'data').glob('miniloto-chunk-*.js')):
 m=re.search(r'\.push\((\[.*\])\);?\s*$',f.read_text(encoding='utf8'),re.S); rows.extend(json.loads(m.group(1)))
extra=json.loads((root/'data'/'miniloto-1416-verified.json').read_text(encoding='utf8'));rows.append([extra['draw'],extra['date'],*extra['main'],extra['bonus']]);h={int(r[0]):r[2:7] for r in rows}
out={'n':0,'ge3':0,'ge4':0,'eq5':0,'number':0,'pair':0,'triple':0,'hits':[]};detail=[]
for x in p['records']:
 w=h[x['draw']];ts=x['tickets']; union=set(itertools.chain.from_iterable(ts));pairs=set(itertools.chain.from_iterable(itertools.combinations(a,2) for a in ts));triples=set(itertools.chain.from_iterable(itertools.combinations(a,3) for a in ts));best=max(len(set(a)&set(w)) for a in ts);m={'best':best,'number':len(set(w)&union),'pair':len(set(itertools.combinations(w,2))&pairs),'triple':len(set(itertools.combinations(w,3))&triples)};out['n']+=1
 for key in ('number','pair','triple'):out[key]+=m[key]
 out['ge3']+=int(best>=3);out['ge4']+=int(best>=4);out['eq5']+=int(best==5)
 if best==5:out['hits'].append(x['draw'])
 detail.append({'draw':x['draw'],**m})
res={'model':'old committee cap2-3-4, no anti-support','warning':'previously explored historical period; hindsight selection and later model research', 'period':[1117,1416],'summary':out,'detail':detail}
(root/'research'/'committee-isolated-last300-evaluation.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(out))