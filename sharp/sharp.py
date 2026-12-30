# Installed Self-play bot under equal-start attack at table sharpness 2 and 1.5. R-NaD (installed) and the GRU at 2 repeat the Mac's settings on this device.
shutil.copyfile(root/'sharp.py',run/'sharp.py')
paths['self72']=study/'screen'/'self72.pt';paths['rnad81']=study/'corrected'/'rnad81.pt'
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2))
def sharp(k,power,seed):
 name=f'attack-{k}-{power}-{seed}';dst=run/name
 if (dst/'report.json').exists():return
 if dst.exists():dst.rename(run/(name+'.partial'))
 call(name,'response','--start',paths[k],'--target',paths[k],'--target-sharpness',power,'--device','cuda','--seed',seed,'--updates',128,'--games',2048,'--minibatch',4096,'--lr',.0006,'--eval-every',64,'--dev-games',8192,'--out',dst)
 r=json.loads((dst/'report.json').read_text());assert r['target_id']==r['source_id']==fp(paths[k]) and r['target_sharpness']==power
pool([(sharp,k,p,s)for s in (6802,6803)for k,p in (('self72',1.5),('self72',2.),('rnad81',1.5),('rnad81',2.),('base',2.))])
