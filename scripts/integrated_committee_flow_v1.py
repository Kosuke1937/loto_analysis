import json, pathlib, collections
import numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
code=(root/'scripts'/'committee_last300_isolated.py').read_text(encoding='utf8').split('\nrecords=[]')[0]
scope={'__file__':str(root/'scripts'/'committee_last300_isolated.py')}
exec(compile(code,'committee-components','exec'),scope)
draws=scope['draws']; combos=scope['combos']; a1=scope['a1_score']; a2=scope['a2_score']; z=scope['z']; top=scope['top_indices']; final10=scope['final10']
def flows(t):
 f=np.full(32,4,np.int8)
 def put(nums,k):
  for n in nums:
   n=int(n)
   if 1<=n<=31 and f[n]==4:f[n]=k
 prev=draws[t-1]; prev2=draws[t-2];put(prev,0);put([int(n)+d for n in prev for d in (-1,1)],1);put([int(n)+d for n in prev2 for d in (-1,0,1)],2)
 for row in draws[t-5:t-2]:put(row,3)
 return f
def cell(n,f):
 q=f[n]; a=(q==0).sum(axis=-1);bc=((q==1)|(q==2)).sum(axis=-1);d=(q==3).sum(axis=-1)
 b=(n<10).sum(axis=-1)*216+((n>=10)&(n<20)).sum(axis=-1)*36+((n>=20)&(n<30)).sum(axis=-1)*6+(n>=30).sum(axis=-1)
 return (((a*6+bc)*6+d)*1296+b).astype(int)
history_cells=np.array([int(cell(draws[u],flows(u))) for u in range(699,1399)])
records=[]
for rr in range(1200,1400):
 t=rr-1;freq=np.bincount(history_cells[t-500-699:t-699],minlength=300000)
 code=cell(combos,flows(t)); add=np.log1p(freq[code]).astype(np.float32)
 comm=z(a1(t))+.15*z(a2(t));mix=comm+.15*z(add)
 b=final10(comm,top(comm,5000));q=final10(mix,top(mix,5000));records.append({'draw':rr,'base':[list(map(int,combos[i])) for i in b],'integrated':[list(map(int,combos[i])) for i in q]})
 if rr%25==0: print(rr,flush=True)
(root/'research'/'integrated-committee-flow-v1-predictions.json').write_text(json.dumps({'warning':'exploratory 0.15 fixed, all periods previously researched; not independent','records':records},separators=(',',':')),encoding='utf8')
out={k:{'n':0,'gain4':0,'loss4':0,'gain5':0,'loss5':0} for k in ['development','check']};details=[]
for r in records:
 w=set(map(int,draws[r['draw']-1]));v={k:max(len(w&set(a)) for a in r[k]) for k in ('base','integrated')};o=out['development' if r['draw']<=1299 else 'check'];o['n']+=1
 for name in ['base','integrated']:
  s=o.setdefault(name,{'ge3':0,'ge4':0,'eq5':0});s['ge3']+=v[name]>=3;s['ge4']+=v[name]>=4;s['eq5']+=v[name]==5
 o['gain4']+=v['integrated']>=4 and v['base']<4;o['loss4']+=v['integrated']<4 and v['base']>=4;o['gain5']+=v['integrated']==5 and v['base']<5;o['loss5']+=v['integrated']<5 and v['base']==5;details.append({'draw':r['draw'],**v})
(root/'research'/'integrated-committee-flow-v1-evaluation.json').write_text(json.dumps({'warning':'exploratory known history, not independent; model not approved','periods':out,'details':details},indent=2),encoding='utf8');print(json.dumps(out),flush=True)