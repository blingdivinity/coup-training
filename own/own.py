# Harder check: each attacker starts as a copy of its target (25%), removing the GRU-start handicap. Base's usual attacks already do this.
shutil.copyfile(root/'own.py',run/'own.py')
for k in ('rnad81','rnad82'):paths[k]=study/'corrected'/(k+'.pt')
for k in ('self71','self72','history71','history72'):paths[k]=study/'screen'/(k+'.pt')
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2))
pool([(attack,k,5802,160,8192,paths[k])for k in ('rnad81','self72','self71','rnad82','history71','history72')],2)
signal('attack5802')
