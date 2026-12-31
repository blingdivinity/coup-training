# The owner stopped the second 50% copy. Finish the 75% second copy's attack; the first copies' attacks run separately in the same folder.
shutil.copyfile(root/'push.py',run/'push-tail.py')
for k in ('most91u1152','half91u1152','most92u1152'):paths[k]=run/(k+'.pt')
while not all((run/f'attack-{k}-5804'/'report.json').exists()for k in ('most91u1152','half91u1152')):time.sleep(10)
attack('most92u1152',5804,160,8192,paths['most92u1152'])
(run/'ids').write_text(json.dumps({k:fp(v)for k,v in paths.items()},indent=2));signal('attack5804')
