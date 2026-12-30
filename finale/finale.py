import statistics as st
shutil.copyfile(root/'finale.py',run/'finale.py');screen=study/'screen';experiment=study/'improve'
# Changed 2026-12-30 16:52 UTC at the owner's request, after cross-play but before any population attack result:
# neural opponents only (held-out win share and margin against the base); subtract the attacker's wins.
def get(p):return json.loads(p.read_text())
def score(k):
 def win(a,b,field='checkpoint'):return get(screen/f'{a}_{b}.json')['matchups'][field]['win_share']
 field=win(k,'foreign');margin=win(k,'base')-win('base',k)
 attacked=st.mean(get(screen/f'attack-{k}-{s}'/'report.json')['checks'][-1]['win_share']for s in (4202,4203))
 return .5*(field+margin)-attacked
scores={k:st.mean(score(k+str(s))for s in (71,72)) for k in ['focused','diverse','varied','self','history']}
choice=max(scores,key=scores.get)+'71';mark('selection '+choice);(run/'choice').write_text(json.dumps(dict(choice=choice,scores=scores)))
for f in experiment.glob('*.pt'):paths[f.stem]=f
paths['selected']=screen/(choice+'.pt');paths.update({k:study/'corrected'/(k+'.pt') for k in ('rnad81','rnad82')});players=['rnad81','rnad82','selected','base','direct91','fusion91','direct92','fusion92'];(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()}))
pool([(match,'selected',j,5801,8192)for j in ('base','foreign','transfer')]+[(match,'base','selected',5801,8192)]+[(match,k,j,5801,8192)for k in ('rnad81','rnad82')for j in ('base','foreign','transfer','selected')]+[(match,j,k,5801,8192)for k in ('rnad81','rnad82')for j in ('base','selected')])
# Reuse attacks already run by lead.py on the identical checkpoint with identical settings.
while (root/'lead.pid').exists() and not (root/'lead-done').exists() and Path('/proc/'+(root/'lead.pid').read_text().strip()).exists():time.sleep(5)
for seed in (5802,5803):
 src=study/'lead'/f'attack-{choice}71-{seed}';dst=run/f'attack-selected-{seed}'
 if (src/'report.json').exists() and not dst.exists():
  assert get(src/'report.json')['target_id']==fp(paths['selected']);shutil.copytree(src,dst)
for seed in (5802,5803):
 pool([(attack,k,seed,160) for k in players]);signal('attack'+str(seed))
