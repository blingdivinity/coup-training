# Goal: >=40% in the six-bot lobby AND equal-start attackers near 30% or less. Weight blends of an R-NaD and a varied self-play bot; no training.
# i50 = rnad81 + mix92b. Replications with independent parents: j50 = rnad82 + mix91b, quad = all four. Also other self-play partners.
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint as rd,write_checkpoint
shutil.copyfile(root/'soup.py',run/'soup.py');U=root/'up'/'scout';V=study/'variety';C=study/'corrected'
def save(label,states):
 dst=run/(label+'.pt');paths[label]=dst
 if not dst.exists():write_checkpoint(dst,average([rd(f)for f in states]))
def take(label):
 dst=run/(label+'.pt');paths[label]=dst
 if not dst.exists():shutil.copyfile(U/(label+'.pt'),dst)
for k in ('i25','i50','i75','slowi50','rnad81m','rnad82m','rnadpair','slow91m','slow92m'):take(k)
r1,r2,m1,m2=C/'rnad81.pt',C/'rnad82.pt',V/'mix91b.pt',V/'mix92b.pt'
save('j50',[r2,m1]);save('k50',[r1,m1]);save('l50',[r2,m2]);save('quad',[r1,r2,m1,m2])
save('rc50',[r1,study/'gate'/'cool91b.pt']);save('rb50',[r1,study/'blend'/'blend92.pt']);save('rs50',[r1,study/'screen'/'self72.pt'])
paths['rnad81'],paths['mix92b']=r1,m2
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2))
every=[k for k in paths if k not in ('base','foreign')]
def lobby(k):
 dst=run/f'lobby-{k}.json'
 if not dst.exists():call('lobby-'+k,'/root/up/lobby','--model',paths[k],'--out',dst)
pool([(lobby,k)for k in every]);signal('scores')
win=lambda k:json.loads((run/f'lobby-{k}.json').read_text())['match']['win_share']
mark('lobby '+' '.join(f'{k}={100*win(k):.1f}'for k in sorted(every,key=win,reverse=True)))
order=['i50','j50','quad','i25','i75','k50','l50','rnad81m','slow92m','slow91m','rc50','rb50','rs50','rnadpair','slowi50']
pool([(attack,k,5804,160,8192,paths[k])for k in order]);signal('attack5804')
