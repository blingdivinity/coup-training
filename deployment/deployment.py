shutil.copyfile(root/'deployment.py',run/'deployment.py')
for f in (study/'improve').glob('*.pt'):paths[f.stem]=f
for f in (study/'screen').glob('*.pt'):paths[f.stem]=f
for k in ('base','bridge','direct91','fusion91','direct92','fusion92'):
 match(k,'base',2,5801);match(k,'t51',2,5801);match('t51',k,2,5801)
 if k!='base':match('base',k,2,5801)
 match(k,'pool',2,5801)
signal('improved')
for f in sorted((study/'screen').glob('*.pt')):
 match(f.stem,'t51',2,5801);match('t51',f.stem,2,5801)
