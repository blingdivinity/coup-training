# Neural-only self-play from the installed GRU: 2,304 updates x 1,024 games. Update 576 matches the 'self' curriculum's games.
# Reference/anchor interval for R-NaD stays 48, as in the short corrected run. No selection: grade 576 and the last policy.
shutil.copyfile(root/'long.py',run/'long.py')
runs=[('rnad91','rnad',91,48),('ppo91','ppo',91,192),('rnad92','rnad',92,48),('ppo92','ppo',92,192)];names=[]
def one(label,method,seed,interval):
 algorithm(label,method,seed,False,steps=2304,interval=interval);assert fp(trained/label/'initial.pt')==fp(base)
 last=snapshot(label,method,2304,True);early=snapshot(label,method,576);snapshot(label,method,1152)
 for k in (early,f'{label}x1152',last):match(k,'base',5801);match(k,'foreign',5801)
pool([(one,*r)for r in runs],2)
last=[r[0]for r in runs];early=[k+'x576'for k in last]
paths.update({'short':study/'corrected'/'rnad81.pt','self71':study/'screen'/'self71.pt','history71':study/'screen'/'history71.pt'})
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('trained')
rivals=['short','self71','history71']
pool([(match,k,'transfer',5801)for k in last+early]+[(match,'base',k,5801)for k in last+early]+[(match,k,j,5801)for k in last for j in rivals]+[(match,j,k,5801)for k in last for j in rivals]+[(match,k,j,5801)for k,j in itertools.permutations(last,2)]);signal('scores')
for seed in (5802,5803):
 pool([(attack,k,seed,160)for k in last+early]);signal('attack'+str(seed))
