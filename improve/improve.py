import statistics as st
sys.path.insert(0,str(code/'lab/train'))
from run import read_checkpoint,write_checkpoint
from average import average
from pathlib import Path
shutil.copyfile(root/'improve.py',run/'improve.py')
methods=study/'methods';fixed=study/'fixed';screen=study/'screen'
# Anchor in the installed policy to recover transfer. No tuning on development matches.
branches=[methods/f'{k}{seed}.pt' for k in ('ppo','rnad') for seed in (81,82)]
rivals=[p for pair in zip(branches,[fixed/f.name for f in branches])for p in pair]
paths['bridge']=run/'bridge.pt'
if not paths['bridge'].exists():
 weight=average([read_checkpoint(p) for p in branches+[base]*4]);weight['params']={'experiment':'bridge'};weight.pop('source_id',None);write_checkpoint(paths['bridge'],weight)
def adapt(k,seed,start):
 dest=trained/k
 if paths[k].exists():return
 if dest.exists():dest.rename(trained/(k+'.partial-'+str(int(time.time()))))
 call(k,'run','train','main','--from-model',start,'--device','cuda','--seed',seed,'--games',2048,'--parallel',2048,'--updates',128,'--minibatch',8192,'--lr',.00025,'--entropy',.03,'--belief-weight',.01,'--opponents','varied','--policy',tab,'--styles','--spar',*rivals,'--out',dest)
 rows=[json.loads(x) for x in (dest/'metrics.jsonl').read_text().splitlines()];assert len(rows)==128
 assert {x['sparring']['exploiter'] for x in rows}==set(range(8))
 shutil.copyfile(dest/'policy.pt',paths[k]);mark('saved '+k)
labels=['bridge'];jobs=[]
for seed in (91,92):
 for name,start in [('direct',base),('fusion',paths['bridge'])]:
  k=name+str(seed);labels.append(k);paths[k]=run/(k+'.pt');jobs.append((adapt,k,seed,start))
pool(jobs,1);signal('trained')
# Complete the main treatment-alone comparison even when time is tight.
players=['base',*labels];(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()}))
for k in players:
 for j in ['base','foreign','transfer']:match(k,j,5801,8192)
 if k!='base':match('base',k,5801,8192)
signal('scores')
