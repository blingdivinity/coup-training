# Is averaging the last four saved versions what makes the installed self-play bot hard to exploit?
# blend9x: 12x-long PPO, mean of updates 1728..2304. mid9x: mean of 192, 384, 576 (the installed bot's training budget; coarser spacing).
# raw7x: the installed recipe WITHOUT averaging (its last cycle). self72: with averaging, at this longer attack. Same attacks as long.py/own.py.
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint,write_checkpoint
shutil.copyfile(root/'blend.py',run/'blend.py')
def mean(label,files):
 dst=run/(label+'.pt');paths[label]=dst
 if not dst.exists():write_checkpoint(dst,average([read_checkpoint(f)for f in files]))
for s in (91,92):
 d=study/'longtraining'/f'ppo{s}'
 mean(f'blend{s}',[d/f'policy-{u}.pt'for u in (1728,1920,2112,2304)]);mean(f'mid{s}',[d/f'policy-{u}.pt'for u in (192,384,576)])
 paths[f'ppo{s}']=study/'long'/f'ppo{s}.pt'
for s in (71,72):
 paths[f'raw{s}']=study/'screentraining'/f'self{s}'/'policy-5.0'/'policy.pt';paths[f'self{s}']=study/'screen'/f'self{s}.pt'
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
new=['blend91','blend92','raw72','raw71','mid91','mid92']
pool([(match,k,j,5801)for k in new for j in ('base','foreign','self72')if k!=j]+[(match,'self72',k,5801)for k in new]);signal('scores')
own=lambda k:(attack,k,5804,160,8192,paths[k])   # equal start: attacker copies its target
pool([(attack,k,5802,160)for k in ['blend91','blend92','raw72','raw71','self72','mid91','mid92']]);signal('attack5802')
pool([own(k)for k in ('blend91','blend92','ppo91','ppo92','raw72','raw71','self72','self71')]);signal('attack5804')
pool([(attack,k,5803,160)for k in ['blend91','blend92','raw72','raw71','self72']]);signal('attack5803')
