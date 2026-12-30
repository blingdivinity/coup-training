# Does meeting strong, different neural rivals beat pure self-play? Repeat gate's cool91/cool92 exactly (same start, seeds 391/392, 1,152 updates x 1,024 games,
# LR .0002, mean of the last four versions), except that two seats at a quarter of the tables are one frozen rival, rotating by update.
# Rivals: second R-NaD, two slowly anchored R-NaD, one firmly anchored R-NaD, two past-versions bots. Held out: rnad81, firm92, foreign, self72, blend92.
# Rule fixed 30 December before any result. Variety is adopted if, averaged over both seeds against cool91b/cool92b, it either
#  (a) wins at least 1 point more against the five held-out rivals and equal-start attackers win at most 1 point more, or
#  (b) attackers win at least 1 point less and it wins at most 1 point less against the held-out rivals.
import sys as _s,statistics as st;_s.path.insert(0,str(code/'lab/train'))
from average import average
from run import read_checkpoint,write_checkpoint
shutil.copyfile(root/'variety.py',run/'variety.py')
G=study/'gate';C=study/'corrected';A=study/'anchor';S=study/'screen';R=root/'rivals'
rivals=[C/'rnad82.pt',A/'slow92.pt',S/'history71.pt',R/'slow91.pt',S/'history72.pt',R/'firm91.pt']
def one(s):
 label=f'mix{s}';start=study/'longtraining'/f'ppo{s}'/'policy-2304.pt'
 algorithm(label,'ppo',300+s,False,extra=('--from-model',start,'--lr',.0002,'--spar',*rivals),steps=1152,interval=192)
 m=json.loads((trained/label/'run.json').read_text());c=json.loads((study/'deeptraining'/f'cool{s}'/'run.json').read_text())
 assert m['source_id']==c['source_id']==fp(start) and m['streams']==c['streams'] and m['spar_ids']==[fp(r)for r in rivals]
 assert {k:v for k,v in m['params'].items() if k!='spar'}==c['params']
 dst=run/(label+'b.pt');paths[label+'b']=dst
 if not dst.exists():write_checkpoint(dst,average([read_checkpoint(trained/label/f'policy-{u}.pt')for u in range(576,1153,192)]))
pool([(one,s)for s in (91,92)],2)
new=['mix91b','mix92b'];old=['cool91b','cool92b']
for k in old:paths[k]=G/(k+'.pt')
paths.update(short=C/'rnad81.pt',firm92=A/'firm92.pt',self72=S/'self72.pt',blend92=study/'blend'/'blend92.pt')
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
held=('short','firm92','foreign','self72','blend92')
pool([(match,k,j,5801)for k in new for j in (*held,'base')]+[(match,k,'firm92',5801)for k in old]+[(match,j,k,5801)for k in new for j in ('short','firm92','self72','blend92')]+[(match,j,k,5801)for k in old for j in ('short','firm92')]+[(match,a,b,5801)for a,b in (('mix91b','cool91b'),('cool91b','mix91b'),('mix92b','cool92b'),('cool92b','mix92b'))]);signal('scores')
pool([(attack,k,s,160,8192,paths[k])for s in (5804,5805)for k in new]);signal('attack5804')
def win(a,b):
 f=run/f'{a}_{b}.json';f=f if f.exists() else G/f.name
 return json.loads(f.read_text())['matchups']['checkpoint']['win_share']
at=lambda k,s,d:json.loads((d/f'attack-{k}-{s}'/'report.json').read_text())['checks'][-1]['win_share']
W={n:st.mean(win(k,j)for k in ks for j in held)for n,ks in (('mix',new),('cool',old))};T={'mix':st.mean(at(k,s,run)for k in new for s in (5804,5805)),'cool':st.mean(at(k,s,G)for k in old for s in (5804,5805))}
dw,da=W['mix']-W['cool'],T['mix']-T['cool'];ok=(dw>=.01 and da<=.01)or(da<=-.01 and dw>=-.01)
(run/'decision.json').write_text(json.dumps(dict(adopt=ok,held_out_wins=W,attack_wins=T)));mark(f'decision: {"adopt variety" if ok else "stay with pure self-play"} held-out {dw:+.4f}, attacks {da:+.4f}');signal('decision')
