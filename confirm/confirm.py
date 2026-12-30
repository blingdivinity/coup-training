# The finale's pre-specified attacks that do not depend on the population screen, run early to beat the deadline.
# Same runner, start policy, seeds, updates and grading as finale.py; finished reports are handed to it unchanged.
shutil.copyfile(root/'confirm.py',run/'confirm.py')
for k in ('direct91','direct92','fusion91','fusion92'):paths[k]=study/'improve'/(k+'.pt')
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2))
final=study/'finale';final.mkdir(exist_ok=True)
def early(k,seed):
 attack(k,seed,160)
 name=f'attack-{k}-{seed}';tmp=final/('.'+name)
 if not (final/name).exists():shutil.copytree(run/name,tmp);tmp.rename(final/name)
for seed in (5802,5803):
 pool([(early,k,seed)for k in ('base','direct91','fusion91','direct92','fusion92')],2)
 signal('attack'+str(seed))
