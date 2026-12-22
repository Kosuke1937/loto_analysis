from conditional import *
h=history()
for t,expected in [(1407,1),(1409,10)]:
    x=conditional(h,t,SCHEDULE[t])
    assert x['tickets']==archived_model({k:v for k,v in h.items() if k<t},t,SCHEDULE[t])
    assert sum(a==b for a,b in zip(x['tickets'],PORTFOLIOS[t]))==expected
    assert x==conditional({k:v for k,v in h.items() if k<t},t,SCHEDULE[t])
    print('PASS conditional',t,expected)
for metric,ban,expected in [('Pair',False,1),('P5T',False,9),('P5T',True,10)]:
    x=conditional(h,1409,SCHEDULE[1409],metric,ban)
    assert sum(a==b for a,b in zip(x['tickets'],PORTFOLIOS[1409]))==expected
    print('PASS metric comparison',metric,ban,expected)
