# Why did long R-NaD lose variety (entropy .38 -> .12) and wins? Two one-factor changes and both together; same start, games and seeds as long.py.
# Control: long/rnad91 and rnad92 at 1,152 updates (eta .02, reference replaced every 48). No behavior is rewarded.
# Judge, fixed in advance: at 1,152 vs the same run's 192, win share vs base and foreign; then attacker wins. Entropy is diagnostic.
shutil.copyfile(root/'anchor.py',run/'anchor.py')
arms={'firm':(.06,48),'slow':(.02,192),'both':(.06,192)};steps=1152;seeds=[int(x)for x in (root/'anchor-seeds').read_text().split()]  # one seed per rental, otherwise identical
def one(arm,seed):
 eta,interval=arms[arm];label=arm+str(seed)
 algorithm(label,'rnad',seed,False,extra=('--eta',eta),steps=steps,interval=interval);assert fp(trained/label/'initial.pt')==fp(base)
 for k in (snapshot(label,'rnad',192),snapshot(label,'rnad',576),snapshot(label,'rnad',steps,True)):
  for j in ('base','foreign'):match(k,j,5801)
pool([(one,a,s)for s in seeds for a in arms],3)
last=[a+str(s)for s in seeds for a in arms]
for s in seeds:paths[f'control{s}']=study/'long'/f'rnad{s}x1152.pt'
paths['short']=study/'corrected'/'rnad81.pt';paths['self72']=study/'screen'/'self72.pt'
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
pool([(match,k,'transfer',5801)for k in last]+[(match,'base',k,5801)for k in last]+[(match,k,j,5801)for k in last for j in ('short','self72')]+[(match,j,k,5801)for k in last for j in ('short','self72')]);signal('scores')
for seed in (5802,5803):
 pool([(attack,k,seed,160)for k in last+[f'control{s}'for s in seeds]]);signal('attack'+str(seed))
