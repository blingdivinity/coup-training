# Does a bigger network help? 285k (x2 wide) and 996k (x4 wide) parameters against 90k. Each starts as an exact playing copy of a varied bot.
# One copy per size at the owner's request, second copies only if the result is close. First pick the recipe by the thresholds fixed on 30 December
# before any pull result, now on the first copies only: adopt the better pull if it
#  wins at least 0.5 points more in lobby v2 with attackers at most 1 point higher, or attackers win at least 1 point less and v2 drops at most 0.5.
# Control: the chosen recipe's own 90k runs. Same start (mix91b), seed 691, 1,152 updates x 1,024 games, LR .0004, half the tables with mixed rivals. One size per rental.
exec((root/'nightlib.py').read_text())
import sys as _s;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint as rd,write_checkpoint
shutil.copyfile(root/'brain.py',run/'brain.py')
S=(91,);seed=91;sizes={'one':(4,),'two':(2,)}[box]
def files(d,a):return [f for s in S for f in (f'{d}/lobby2-{a}{s}u1152.json',f'{d}/attack-{a}{s}u1152-5804/report.json',f'{d}/{a}{s}u1152.pt',f'{d}training/{a}{s}/run.json')]
need=files('push','half')+[f for a in arms for f in files('pull',a)]
pick=None;flags=();note={}
if gather(need,100):
 js=lambda f:json.loads((study/f).read_text())
 for d,a in (('push','half'),*(('pull',a)for a in arms)):
  for s in S:
   h=fp(study/d/f'{a}{s}u1152.pt');assert js(f'{d}/lobby2-{a}{s}u1152.json')['model']==h==js(f'{d}/attack-{a}{s}u1152-5804/report.json')['target_id']
   m,c=js(f'{d}training/{a}{s}/run.json'),js(f'pushtraining/half{s}/run.json');assert all(m[k]==c[k]for k in ('streams','spar_ids','source_id'))
 score=lambda d,a:(st.mean(js(f'{d}/lobby2-{a}{s}u1152.json')['match']['win_share']for s in S),st.mean(js(f'{d}/attack-{a}{s}u1152-5804/report.json')['checks'][-1]['win_share']for s in S))
 ctl=score('push','half');got={a:score('pull',a)for a in arms}
 def passes(x):
  w,t=x[0]-ctl[0],x[1]-ctl[1];return (w>=.005 and t<=.01)or(t<=-.01 and w>=-.005)
 good=[a for a in arms if passes(got[a])];pick=max(good,key=lambda a:got[a][0]-got[a][1])if good else None
 flags=arms.get(pick,());note=dict(control=ctl,arms=got)
(run/f'decision-{box}.json').write_text(json.dumps(dict(pick=pick,complete=bool(note),**note)));mark(f'decision: {pick or "usual recipe"} {note}');signal('decision')
where,arm=('pull',pick)if pick else('push','half')
def one(wide,s):
 label=f'w{wide}s{s}';start=run/f'start-{label}.pt'
 if not start.exists():call('widen-'+label,'widen','--model',source[s],'--wide',wide,'--seed',700+s,'--out',start)
 if wide==4:paths['start-'+label]=start;lobby('start-'+label)
 algorithm(label,'ppo',600+s,False,extra=('--from-model',start,'--lr',.0004,'--spar',*rivals,'--spar-share',.5,*flags),steps=1152,interval=96)
 m=json.loads((trained/label/'run.json').read_text());assert m['architecture']['wide']==wide and m['spar_ids']==[fp(r)for r in rivals] and not members&set(m['spar_ids'])
 for u in (384,768,1152):
  k=f'{label}u{u}';paths[k]=run/(k+'.pt')
  if not paths[k].exists():write_checkpoint(paths[k],average([rd(trained/label/f'policy-{v}.pt')for v in range(u-288,u+1,96)]))
  lobby(k)
pool([(one,w,seed)for w in sizes],1)
big=[f'w{w}s{seed}u1152'for w in sizes];small=study/where/f'{arm}{seed}u1152.pt'
if small.exists():paths['control'+str(seed)]=small
(run/f'ids-{box}').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
pool([(attack,k,5804,160,8192,paths[k])for k in big]+[(attack,k,5802,160)for k in big+(['control'+str(seed)]if small.exists()and box=='two'else[])]);signal('attack5804')
