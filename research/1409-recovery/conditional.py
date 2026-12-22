"""Historical conditional replay only; schedules are observed fixtures, not forecasts."""
import json, re, sys, hashlib
from collections import Counter
from itertools import combinations
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from replay_1407_1409 import SCHEDULE, PORTFOLIOS, model as archived_model
CFG=json.loads(Path(__file__).with_name('config.json').read_text())['conditional']
ROLES=['main']*6+['1407','D-mix','D2-rescue','Tail/Rare']
def history():
    h={}
    for p in sorted((ROOT/'data').glob('miniloto-chunk-*.js')):
        rows=json.loads(re.search(r'\.push\((\[\[.*\]\])\);',p.read_text(),re.S)[1])
        for r in rows:
            if r[0] in h: raise ValueError('duplicate draw')
            h[r[0]]=r[2:7]
    return h
def conditional(h,t,schedule,metric='Triple',ban3=False):
    # Only the 300 prior draws reach the scoring function.
    past={i:h[i] for i in range(t-300,t)}
    if any(len(a)!=5 or sorted(set(a))!=a or min(a)<1 or max(a)>31 for a in past.values()):
        raise ValueError('invalid history')
    pair=Counter(x for a in past.values() for x in combinations(a,2))
    triple=Counter(x for a in past.values() for x in combinations(a,3))
    prev=set(past[t-1]); neighbor={n+k for n in prev for k in (-1,1)}
    prev2={n+k for n in past[t-2] for k in (-1,0,1)}
    prev35={n for i in range(3,6) for n in past[t-i]}
    groups={n:next((g for g,s in zip('ABCD',(prev,neighbor,prev2,prev35)) if n in s),'O') for n in range(1,32)}
    def state(a):
        c=Counter(groups[n] for n in a)
        band=[sum(lo<=n<=hi for n in a) for lo,hi in [(1,9),(10,19),(20,29),(30,31)]]
        fine='-'.join(str(c[g]) for g in 'ABCDO')
        return (f"{c['A']}-{c['B']+c['C']}-{c['D']}",'-'.join(map(str,band))),fine
    cells={k:[] for k in schedule}
    for a in combinations(range(1,32),5):
        st,fine=state(a)
        if st not in cells:continue
        P=sum(pair[x] for x in combinations(a,2));T=sum(triple[x] for x in combinations(a,3))
        score={'Triple':T,'Pair':P,'P5T':P+5*T}[metric]
        cells[st].append((score,a,P,T,fine))
    for a in cells.values():a.sort(key=lambda x:(-x[0],x[1]))
    nc,pc,tc=Counter(),Counter(),Counter()
    results=[];logs=[]
    for i,k in enumerate(schedule):
        skipped=[];eligible=[]
        for rank,(score,a,P,T,fine) in enumerate(cells[k],1):
            reasons=[]
            if ban3 and any(a[j+2]==a[j]+2 for j in range(3)):reasons.append('run3')
            if any(nc[n]>=CFG['number'] for n in a):reasons.append('number_cap')
            if any(pc[x]>=CFG['pair'] for x in combinations(a,2)):reasons.append('pair_cap')
            if any(tc[x]>=CFG['triple'] for x in combinations(a,3)):reasons.append('triple_cap')
            record={'numbers':list(a),'rank':rank,'P':P,'T':T,'score':score,'fine':fine}
            if reasons:
                if not eligible:skipped.append({**record,'reasons':reasons})
            else:
                eligible.append(record)
                if len(eligible)==2:break
        chosen=eligible[0] if eligible else None
        if chosen:
            a=chosen['numbers'];nc.update(a);pc.update(combinations(a,2));tc.update(combinations(a,3))
        results.append(chosen['numbers'] if chosen else None)
        logs.append({'ticket':i+1,'role':ROLES[i] if t==1409 else 'historical-1407','cell':k,'cell_size':len(cells[k]),'selected':chosen,'next_eligible':eligible[1] if len(eligible)>1 else None,'rejected_before_selection':skipped})
    return {'model':'historical-conditional-only','draw':t,'history_start':t-300,'history_end':t-1,'history_sha256':hashlib.sha256(json.dumps(past,sort_keys=True).encode()).hexdigest(),'schedule_source':'observed historical portfolio; not a predictive selector','metric':metric,'ban3':ban3,'tickets':results,'trace':logs,'coverage':{g:{'covered':sum(n in nc for n in groups if groups[n]==g),'total':sum(v==g for v in groups.values())} for g in 'ABCDO'},'union':len(nc),'max_number':max(nc.values(),default=0),'max_pair':max(pc.values(),default=0),'max_triple':max(tc.values(),default=0)}
if __name__=='__main__':
    t=int(sys.argv[1]);h=history()
    if t not in SCHEDULE:raise SystemExit('No observed schedule for this draw; original selector unrecovered')
    out=conditional(h,t,SCHEDULE[t])
    # Reference portfolio only compared after selection.
    out['reference_match_count']=sum(a==b for a,b in zip(out['tickets'],PORTFOLIOS[t]))
    print(json.dumps(out,ensure_ascii=False,indent=2))
