import tempfile, pathlib, shutil, re, json, subprocess, sys
root=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='committee_replay_') as tmp:
 p=pathlib.Path(tmp)
 for d in ('data','scripts','research'): (p/d).mkdir()
 shutil.copy(root/'scripts'/'committee_1395_isolated_replay.py',p/'scripts')
 for f in (root/'data').glob('miniloto-chunk-*.js'):
  text=f.read_text(encoding='utf8'); match=re.search(r'\.push\((\[.*\])\);?\s*$',text,re.S); arr=json.loads(match.group(1))
  for i,row in enumerate(arr):
   if int(row[0])>=1395:arr[i]=[int(row[0]),'2099/01/01',1,2,3,4,5,6]
  (p/'data'/f.name).write_text(text[:match.start(1)]+json.dumps(arr)+text[match.end(1):],encoding='utf8')
 subprocess.run([sys.executable,str(p/'scripts'/'committee_1395_isolated_replay.py')],check=True,capture_output=True,text=True)
 original=json.loads((root/'research'/'committee-1395-independent-replay.json').read_text(encoding='utf8')); modified=json.loads((p/'research'/'committee-1395-independent-replay.json').read_text(encoding='utf8'))
 assert original['tickets']==modified['tickets']
 print('PASS: future 1395+ numbers changed; 1395 candidate tickets unchanged')