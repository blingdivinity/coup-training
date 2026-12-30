# Can training from an R-NaD/self-play blend keep its 40%+ lobby wins and make it hard to exploit? Two independent blends (i50, j50), two recipes:
#  mix: today's best (entropy .03). mag: entropy .003 plus a pull of .3 toward a slow average of itself (rate .005), arXiv 2606.23995.
# Both: 1,152 updates x 1,024 games, LR .0002, varied neural rivals at a quarter of the tables. Grade the mean of updates 576..1152, and mag's own average.
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint as rd,write_checkpoint
shutil.copyfile(root/'polish.py',run/'polish.py')
C=study/'corrected';A=study/'anchor';S=study/'screen';R=root/'rivals'
rivals=[C/'rnad82.pt',A/'slow92.pt',S/'history71.pt',R/'slow91.pt',S/'history72.pt',R/'firm91.pt']
starts={1:study/'soup'/'i50.pt',2:study/'soup'/'j50.pt'};extra={'mix':(),'mag':('--entropy',.003,'--magnet',.3,'--magnet-rate',.005)};names=[]
def lobby(k):
 dst=run/f'lobby-{k}.json'
 if not dst.exists():call('lobby-'+k,'/root/up/lobby','--model',paths[k],'--out',dst)
def one(arm,s):
 label=arm+str(s);algorithm(label,'ppo',500+s,False,extra=('--from-model',starts[s],'--lr',.0002,'--spar',*rivals,*extra[arm]),steps=1152,interval=192)
 m=json.loads((trained/label/'run.json').read_text());assert m['source_id']==fp(starts[s])
 for u in (384,1152):
  k=f'{label}u{u}';paths[k]=run/(k+'.pt')
  if not paths[k].exists():write_checkpoint(paths[k],average([rd(trained/label/f'policy-{v}.pt')for v in ((192,384)if u==384 else range(576,1153,192))]))
  lobby(k)
 if arm=='mag':paths[label+'avg']=trained/label/'magnet-1152.pt';lobby(label+'avg')
pool([(one,a,s)for s in (1,2)for a in extra],2)
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
last=[f'{a}{s}u1152'for s in (1,2)for a in extra]+['mag1avg','mag2avg']
pool([(attack,k,5804,160,8192,paths[k])for k in last]);signal('attack5804')
