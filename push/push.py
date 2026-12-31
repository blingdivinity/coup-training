# Target set by the owner: at least 35% in lobby v2 and equal-start attackers at 35% or less. Restricted-response idea (Johanson et al. 2007):
# split practice between self-play and a mixed table of strong frozen rivals; the split trades wins against safety.
# Start: the two varied bots (mix91b, mix92b). 1,152 updates x 1,024 games, LR .0004, entropy .03. Grade means of saved versions, no selection.
# The 13 rivals include siblings of lobby members in style but no lobby member. Lobby v2 is only for grading.
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint as rd,write_checkpoint
shutil.copyfile(root/'push.py',run/'push.py')
rivals=sorted((root/'shadow').glob('*.pt'));members={l.split()[0]for l in (root/'up2'/'lobby2'/'MANIFEST').read_text().splitlines()}
assert len(rivals)==13 and not members&{fp(r)for r in rivals}
starts={91:study/'variety'/'mix91b.pt',92:study/'variety'/'mix92b.pt'};shares={'half':.5,'most':.75}
def lobby(k):
 dst=run/f'lobby2-{k}.json'
 if not dst.exists():call('lobby2-'+k,'/root/up2/lobby2','--model',paths[k],'--out',dst)
def blend(k,files):
 paths[k]=run/(k+'.pt')
 if not paths[k].exists():write_checkpoint(paths[k],average([rd(f)for f in files]))
 lobby(k)
P=study/'polishtraining'
for a in ('mix1','mag1'):blend('bold-'+a,[P/a/f'policy-{u}.pt'for u in (192,384,576)])
def one(arm,s):
 label=arm+str(s);algorithm(label,'ppo',600+s,False,extra=('--from-model',starts[s],'--lr',.0004,'--spar',*rivals,'--spar-share',shares[arm]),steps=1152,interval=96)
 m=json.loads((trained/label/'run.json').read_text());assert m['source_id']==fp(starts[s]) and not members&set(m['spar_ids'])
 for u in (384,768,1152):blend(f'{label}u{u}',[trained/label/f'policy-{v}.pt'for v in range(u-288,u+1,96)])
pool([(one,a,s)for s in (91,92)for a in shares],2)
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
pool([(attack,f'{a}{s}u1152',5804,160,8192,paths[f'{a}{s}u1152'])for s in (91,92)for a in shares]);signal('attack5804')
pool([(attack,f'{a}{s}u384',5804,160,8192,paths[f'{a}{s}u384'])for s in (91,92)for a in shares]);signal('attackearly')
