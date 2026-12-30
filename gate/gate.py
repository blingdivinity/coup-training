# Spend past 24x only if it has earned it. Rule fixed 30 December before any 24x result.
# Pass = (a) mean equal-start attack wins (5804, 5805) of the two 24x blends is at least 2 points below that of the two 12x blends they continue,
#        and (b) the 24x blends average above 25% against three blend92 (installed Self-play), which averages below 25% against three of them.
import sys as _s,signal as sg,statistics as st;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint,write_checkpoint
shutil.copyfile(root/'gate.py',run/'gate.py')
T=study/'deeptraining'
def procs(word):
 out=[]
 for p in Path('/proc').iterdir():
  if p.name.isdigit():
   try:c=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
   except OSError:continue
   if 'algorithms.py' in c and word in c:out.append(int(p.name))
 return out
trainers=lambda:procs('deeptraining/far')
def send(s):
 for p in trainers():
  try:os.kill(p,s)
  except ProcessLookupError:pass
while not all((T/f'far{s}'/'policy-2304.pt').exists() for s in (91,92)):
 assert Path('/proc/'+(root/'deep.pid').read_text().strip()).exists(),'deep run ended early'
 time.sleep(3)
time.sleep(6);send(sg.SIGSTOP);mark(f'paused {trainers()}')
decided=False
try:
 while not all((T/f'cool{s}'/'policy.pt').exists() for s in (91,92)):time.sleep(3)
 time.sleep(5)
 def mean(label,files):
  dst=run/(label+'.pt');paths[label]=dst
  if not dst.exists():write_checkpoint(dst,average([read_checkpoint(f)for f in files]))
 for s in (91,92):
  mean(f'x24s{s}',[T/f'far{s}'/f'policy-{u}.pt'for u in range(1728,2305,192)]);mean(f'cool{s}b',[T/f'cool{s}'/f'policy-{u}.pt'for u in range(576,1153,192)])
  paths[f'blend{s}']=study/'blend'/f'blend{s}.pt'
 L=study/'longtraining'
 mean('cross12',[L/f'ppo{s}'/f'policy-{u}.pt'for s in (91,92)for u in (1728,1920,2112,2304)])
 mean('cross24',[T/f'far{s}'/f'policy-{u}.pt'for s in (91,92)for u in range(1728,2305,192)])
 paths['self72']=study/'screen'/'self72.pt';paths['short']=study/'corrected'/'rnad81.pt'
 (run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2))
 new=['x24s91','x24s92','cool91b','cool92b','cross12','cross24']
 pool([(match,k,j,5801)for k in new for j in ('blend92','self72','short','base','foreign')]+[(match,j,k,5801)for k in new for j in ('blend92','self72')]);signal('scores')
 own=lambda k,s:(attack,k,s,160,8192,paths[k])
 pool([own(k,5804)for k in new[:5]]+[own(k,5805)for k in ('x24s91','x24s92','blend91','blend92')]);signal('attack5804')
 at=lambda k,s,d=run:json.loads((d/f'attack-{k}-{s}'/'report.json').read_text())['checks'][-1]['win_share']
 win=lambda a,b:json.loads((run/f'{a}_{b}.json').read_text())['matchups']['checkpoint']['win_share']
 X=('x24s91','x24s92');old=st.mean([at(f'blend{s}',5804,study/'blend')for s in (91,92)]+[at(f'blend{s}',5805)for s in (91,92)]);now=st.mean(at(k,s)for k in X for s in (5804,5805))
 ahead=st.mean(win(k,'blend92')for k in X);back=st.mean(win('blend92',k)for k in X)
 ok=old-now>=.02 and ahead>.25 and back<.25
 (run/'decision.json').write_text(json.dumps(dict(go_on=ok,attack_12x=old,attack_24x=now,ahead=ahead,back=back)));decided=True
 mark(f'decision: {"continue to 48x" if ok else "stop at 24x"} attacks {old:.4f} -> {now:.4f}, head to head {ahead:.4f} / {back:.4f}')
 if ok:send(sg.SIGCONT)
 else:
  deep=int((root/'deep.pid').read_text());assert b'deep' in Path(f'/proc/{deep}/cmdline').read_bytes()
  kids=trainers();os.kill(deep,sg.SIGKILL)
  for p in kids:os.kill(p,sg.SIGKILL)
 signal('decision')
 if not ok:pool([own('cool91b',5805),own('cool92b',5805),own('cross12',5805),own('cross24',5804),own('cross24',5805)])
finally:
 if not decided:send(sg.SIGCONT);mark('no decision was made; training resumed')
