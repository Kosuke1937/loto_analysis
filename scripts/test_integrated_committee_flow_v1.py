import pathlib, tempfile, shutil, json, re, subprocess, sys
root=pathlib.Path(__file__).resolve().parents[1]
def run(tmp,alter):
 p=pathlib.Path(tmp)
 for d in ('scripts','data','research'):(p/d).mkdir(exist_ok=True)
 shutil.copy(root/'scripts'/'committee_last300_isolated.py',p/'scripts')
 text=(root/'scripts'/'integrated_committee_flow_v1.py').read_text(encoding='utf8').replace('range(1200,1400)','range(1395,1396)')
 (p/'scripts'/'integrated_committee_flow_v1.py').write_text(text,encoding='utf8')
 for f in (root/'data').glob('miniloto-chunk-*.js'):
  text=f.read_text(encoding='utf8');m=re.search(r'\.push\((\[.*\])\);?\s*$',text,re.S);arr=json.loads(m.group(1))
  if alter:
   for i,r in enumerate(arr):
    if int(r[0])>=1395:arr[i]=[r[0],'2099/01/01',1,2,3,4,5,6]
  (p/'data'/f.name).write_text(text[:m.start(1)]+json.dumps(arr)+text[m.end(1):],encoding='utf8')
 subprocess.run([sys.executable,str(p/'scripts'/'integrated_committee_flow_v1.py')],check=True,capture_output=True,text=True)
 return json.loads((p/'research'/'integrated-committee-flow-v1-predictions.json').read_text(encoding='utf8'))['records']
with tempfile.TemporaryDirectory(prefix='integrated-a-') as a,tempfile.TemporaryDirectory(prefix='integrated-b-') as b:
 assert run(a,False)==run(b,True)
 print('PASS: 1395 target and future changed; both model predictions unchanged')