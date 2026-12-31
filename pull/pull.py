# Does pulling the bot toward a slow average of itself (arXiv 2606.23995) beat the constant nudge toward every move, from our best bots?
# Control: push/half91, half92 (entropy .03). Same starts, seeds 691/692, rivals, 1,152 updates x 1,024 games, LR .0004. Only the pull differs.
#  soft: strength .3, average takes 0.5% per update, entropy .003 (as in the first hint). firm: strength 1, otherwise the same.
exec((root/'nightlib.py').read_text())
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint as rd,write_checkpoint
shutil.copyfile(root/'pull.py',run/'pull.py')
def one(arm,s):
 label=arm+str(s);algorithm(label,'ppo',600+s,False,extra=('--from-model',source[s],'--lr',.0004,'--spar',*rivals,'--spar-share',.5,*arms[arm]),steps=1152,interval=96)
 m=json.loads((trained/label/'run.json').read_text());assert m['source_id']==fp(source[s]) and not members&set(m['spar_ids'])
 for u in (384,768,1152):
  k=f'{label}u{u}';paths[k]=run/(k+'.pt')
  if not paths[k].exists():write_checkpoint(paths[k],average([rd(trained/label/f'policy-{v}.pt')for v in range(u-288,u+1,96)]))
  lobby(k)
 paths[label+'avg']=trained/label/'magnet-1152.pt';lobby(label+'avg')
pool([(one,a,s)for a,s in jobs],2)
(run/f'ids-{box}').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
pool([(attack,f'{a}{s}u1152',5804,160,8192,paths[f'{a}{s}u1152'])for a,s in jobs]);signal('attack5804')
