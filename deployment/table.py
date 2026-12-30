from pathlib import Path
import hashlib,json,os,shutil,sys,time,subprocess
root=Path('/root');code=root/'table';study=root/'study';phase=sys.argv[1];run=study/phase;run.mkdir(exist_ok=True)
os.chdir(code/'lab/train');shutil.copyfile(__file__,run/'table.py');shutil.copyfile(code/'REVISION',run/'REVISION');base=root/'coup/models/main-4.pt';tab=root/'coup/models/policy.bin'
paths=dict(base=base,t51=code/'models/main-4-t51.pt',foreign=root/'coup/models/foreign.pt')
def fp(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def signal(s): (root/(phase+'-'+s)).write_text('done\n')
def call(tag,script,*argv):
 cmd=[sys.executable,'-u',script+'.py',*map(str,argv)];t=time.monotonic();print(time.strftime('%H:%M:%S'),tag,'start')
 with (run/(tag+'.log')).open('a') as f:
  print(json.dumps(cmd),file=f,flush=True);r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError((tag,r.returncode,(run/(tag+'.log')).read_text()[-1300:]))
 print(time.strftime('%H:%M:%S'),tag,round(time.monotonic()-t,2))
def match(label,opp,power,seed=4201,games=8192):
 name=f'{label}_{opp}_{power}';out=run/(name+'.json');args=['--sequence'] if label=='t51' else []
 if opp=='pool':args+=['--against','shifting,reactive,mixed,tabular','--policy',tab]
 elif label==opp:args+=['--against','self']
 else:args+=['--against','checkpoint','--opponent',paths[opp]]
 if not out.exists():call(name,'run','evaluate','main','--model',paths[label],'--device','cuda','--sharpness',power,'--seed',seed,'--games',games,'--parallel',2048,'--turn-limit',400,'--retries',*args,'--out',out)
 r=json.loads(out.read_text());assert r['model_id']==fp(paths[label]) and r.get('sharpness',1)==power and r['split']=='dev'
 for m in r['matchups'].values(): assert m['starts']==games and (opp=='pool' or label==opp or m['opponent_id']==fp(paths[opp]))
def attack(label,seed,steps=128,games=8192):
 name=f'attack-{label}-{seed}';dst=run/name
 if not (dst/'report.json').exists():
  if dst.exists():dst.rename(run/('partial-'+name+'-'+str(int(time.time()))))
  call(name,'response','--start',base,'--target',paths[label],'--target-sharpness',2,'--device','cuda','--seed',seed,'--updates',steps,'--games',2048,'--minibatch',4096,'--lr',.0006,'--eval-every',steps,'--dev-games',games,'--out',dst)
 r=json.loads((dst/'report.json').read_text());assert r['target_sharpness']==2 and r['target_id']==fp(paths[label]) and r['checks'][-1]['update']==steps
if phase=='table':
 for p in (2,1):
  for k in ['base','t51']:
   for j in ['base','t51','pool','foreign']:match(k,j,p)
 signal('scores')
 for s in (4202,4203):
  for k in ('t51','base'):attack(k,s)
elif phase=='crossover':
 for f in sorted((study/'screen').glob('*.pt')):
  paths[f.stem]=f
  for p in (1,2):
   match(f.stem,'t51',p);match('t51',f.stem,p)
else:exec((root/(phase+'.py')).read_text())
(run/'ids').write_text(json.dumps({k:fp(v) for k,v in paths.items()}));signal('done')
