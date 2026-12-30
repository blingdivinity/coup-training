shutil.copyfile(root/'corrected.py',run/'corrected.py')
# Run on this separate, verified source tree. No change to league, controls, or previously frozen models.
allnames=[];byseed={}
for seed in (81,82):
 keys=[(m+str(seed),m,seed,False) for m in ('rnad','escher','psro')]
 keys.extend(('f'+m+str(seed),m,seed,True) for m in ('rnad','escher'))
 def do(label,method,s,fixed):
  algorithm(label,method,s,fixed);steps=128 if fixed else 192
  assert fp(trained/label/'initial.pt')==fp(base)
  snapshot(label,method,steps,True)
  for n in range(1,4):
   probe=snapshot(label,method,n*steps//4);match(probe,'base',4801)
  for j in ['base','transfer','foreign']:match(label,j,4801)
  match('base',label,4801)
 pool([(do,*row)for row in keys],2);allnames.extend(k for k,*_ in keys);byseed[seed]=[k for k,m,s,fix in keys if not fix]
 (run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()}));signal('seed'+str(seed))
signal('trained')
for seed in (4802,4803):
 pool([(attack,k,seed,128) for m in ('rnad','escher','psro')for s in (81,82)for k in (m+str(s),)],2)
 signal('attack'+str(seed))
