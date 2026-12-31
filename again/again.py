# Second copy of longer.py, from the softer pull's own second copy (soft92), new seed. Everything else identical.
# Same recipe: LR .0004, entropy .003, pull .3 toward an average taking .5% per update, half the tables with mixed rivals. New: 14 rivals (adds the bluff-catcher)
# and joint play. The slow average restarts at the continued bot. Grade means of the last four saved versions; no selection beyond reporting the curve.
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint as rd,write_checkpoint
shutil.copyfile(root/'again.py',run/'again.py')
rivals=sorted((root/'league14').glob('*.pt'));members={l.split()[0]for l in (root/'up2'/'lobby2'/'MANIFEST').read_text().splitlines()}
assert len(rivals)==14 and not members&{fp(r)for r in rivals}
start=study/'pulltraining'/'soft92'/'policy-1152.pt'
algorithm('soft92c','ppo',1092,False,extra=('--from-model',start,'--lr',.0004,'--entropy',.003,'--magnet',.3,'--magnet-rate',.005,'--spar',*rivals,'--spar-share',.5,'--joint'),steps=3456,interval=96)
def lobby(k):
 dst=run/f'lobby2-{k}.json'
 if not dst.exists():call('lobby2-'+k,'/root/up2/lobby2n','--model',paths[k],'--out',dst)
for u in (1152,2304,3456):
 k=f'again{1152+u}';paths[k]=run/(k+'.pt')
 if not paths[k].exists():write_checkpoint(paths[k],average([rd(trained/'soft92c'/f'policy-{v}.pt')for v in range(u-288,u+1,96)]))
 lobby(k)
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
pool([(attack,k,5804,160,8192,paths[k])for k in ('again4608',)]);signal('attack5804')
