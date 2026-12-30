# Continue both 12x self-play runs to 48x (9,216 updates in all), always grading the mean of the last four saved versions.
# far: 12x -> 36x at LR .0006; fine: 36x -> 48x at .0002; cool: 12x -> 18x at .0002, which separates the lower rate from longer practice.
# Self-play only. No scripted opponents, no behavior rewards. Fixed in advance: judge by equal-start attacks (5804), then wins vs blend91/92, self72 and foreign.
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint,write_checkpoint
shutil.copyfile(root/'deep.py',run/'deep.py')
def stage(label,start,seed,steps,lr):
 algorithm(label,'ppo',seed,False,extra=('--from-model',start,'--lr',lr),steps=steps,interval=192)
 meta=json.loads((trained/label/'run.json').read_text());assert fp(trained/label/'initial.pt')==fp(start)==meta['source_id'] and meta['params']['lr']==lr
def mean(label,source,last):
 dst=run/(label+'.pt');paths[label]=dst
 if not dst.exists():write_checkpoint(dst,average([read_checkpoint(trained/source/f'policy-{u}.pt')for u in range(last-576,last+1,192)]))
def line(s):
 old=study/'longtraining'/f'ppo{s}'/'policy-2304.pt'
 stage(f'far{s}',old,100+s,4608,.0006);mean(f'x24s{s}',f'far{s}',2304);mean(f'x36s{s}',f'far{s}',4608)
 stage(f'fine{s}',trained/f'far{s}'/'policy-4608.pt',200+s,2304,.0002);mean(f'x48s{s}',f'fine{s}',2304)
def cool(s):
 stage(f'cool{s}',study/'longtraining'/f'ppo{s}'/'policy-2304.pt',300+s,1152,.0002);mean(f'cool{s}b',f'cool{s}',1152)
pool([(line,91),(line,92),(cool,91),(cool,92)],3)
new=[f'{k}s{s}'for k in ('x24','x36','x48')for s in (91,92)]+['cool91b','cool92b']
for s in (91,92):paths[f'blend{s}']=study/'blend'/f'blend{s}.pt'
paths['self72']=study/'screen'/'self72.pt';paths['short']=study/'corrected'/'rnad81.pt'
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
rivals=('blend91','blend92','self72','short')
pool([(match,k,j,5801)for k in new for j in ('base','foreign','transfer',*rivals)]+[(match,j,k,5801)for k in new for j in ('base',*rivals)]);signal('scores')
order=['x48s91','x48s92','cool91b','cool92b','x36s91','x36s92','x24s91','x24s92']
pool([(attack,k,5804,160,8192,paths[k])for k in order]);signal('attack5804')
pool([(attack,k,5802,160)for k in order]);signal('attack5802')
