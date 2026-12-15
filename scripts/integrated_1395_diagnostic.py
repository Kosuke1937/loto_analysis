import pathlib, json, collections
root=pathlib.Path(__file__).resolve().parents[1]
source=(root/'scripts'/'integrated_committee_flow_v1.py').read_text(encoding='utf8').split('\nhistory_cells=')[0]
scope={'__file__':str(root/'scripts'/'integrated_committee_flow_v1.py')};exec(compile(source,'integrated-components','exec'),scope)
np=scope['np'];draws=scope['draws'];combos=scope['combos'];cell=scope['cell'];flows=scope['flows'];z=scope['z'];a1=scope['a1'];a2=scope['a2'];t=1394
win=np.array([20,25,26,27,31]);idx=np.flatnonzero(np.all(combos==win,axis=1))[0];freq=collections.Counter(int(cell(draws[u],flows(u))) for u in range(t-500,t));codes=cell(combos,flows(t));extra=np.array([np.log1p(freq.get(int(k),0)) for k in codes],np.float32);raw=z(a1(t))+.15*z(a2(t));m=raw+.15*z(extra)
out={'draw':1395,'history_end':1394,'prior_joint_count':freq.get(int(codes[idx]),0),'joint_z':float(z(extra)[idx]),'raw_score':float(raw[idx]),'mixed_score':float(m[idx]),'raw_competition_rank':1+int(np.sum(raw>raw[idx])),'mixed_competition_rank':1+int(np.sum(m>m[idx])),'note':'rank diagnostics post-result; final ticket selection also uses diversity constraints'}
for name,score in [('base',raw),('integrated',m)]:
 top=scope['top'](score,5000)[:1500];greedy=scope['final10'](score,scope['top'](score,5000));cap=next((c for c in (2,3,4) if len(scope['final10'].__globals__['greedy'](top,10,1,2,c,False))>=10),4);pos=list(map(int,top)).index(int(idx)); earlier=[int(i) for i in greedy if list(map(int,top)).index(int(i))<pos];nc=collections.Counter();pc=collections.Counter();tc=collections.Counter()
 import itertools
 for i in earlier:
  a=list(map(int,combos[i]));nc.update(a);pc.update(itertools.combinations(a,2));tc.update(itertools.combinations(a,3))
 a=list(map(int,win));out[name+'_greedy']={'cap':cap,'earlier_selected':len(earlier),'blocked_numbers':[n for n in a if nc[n]>=cap],'blocked_pairs':[p for p in itertools.combinations(a,2) if pc[p]>=2],'blocked_triples':[p for p in itertools.combinations(a,3) if tc[p]>=1]}
(root/'research'/'integrated-1395-diagnostic.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out))