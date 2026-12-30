# Finale attacks that need no selection, plus both neural-only recipes so whichever is selected is already attacked.
# Same start policy, seeds, updates and grading as finale.py.
shutil.copyfile(root/'lead.py',run/'lead.py')
for k in ('rnad81','rnad82'):paths[k]=study/'corrected'/(k+'.pt')
for k in ('self71','history71'):paths[k]=study/'screen'/(k+'.pt')
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2))
final=study/'finale'
def early(k,seed):
 attack(k,seed,160)
 name=f'attack-{k}-{seed}';tmp=final/('.'+name)
 if k.startswith('rnad') and not (final/name).exists():shutil.copytree(run/name,tmp);tmp.rename(final/name)
for seed in (5802,5803):
 pool([(early,k,seed)for k in ('rnad81','rnad82','self71','history71')],2)
 signal('attack'+str(seed))
