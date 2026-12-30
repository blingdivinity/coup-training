from pathlib import Path
import os,sys,subprocess,concurrent.futures as cf,hashlib,json,time,itertools,shutil
root=Path('/root'); code=root/'coup'; models=code/'models';base=models/'main-4.pt';tab=models/'policy.bin';foreign=models/'foreign.pt'
os.chdir(code/'lab/train')
phase=sys.argv[1]; study=root/'study'; study.mkdir(exist_ok=True);run=study/phase;run.mkdir(exist_ok=True)
log=run/'logs'; log.mkdir(exist_ok=True); trained=study/(phase+'training'); trained.mkdir(exist_ok=True)
shutil.copyfile(__file__,run/'schedule.py');shutil.copyfile(code/'REVISION',run/'REVISION')
def fp(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def signal(s): (root/(phase+'-'+s)).write_text('done\n')
def call(name,script,*args):
    cmd=[sys.executable,'-u',script+'.py',*map(str,args)]; t=time.monotonic(); mark(name+' start')
    with (log/(name+'.log')).open('a') as f:
        print(json.dumps(cmd),file=f,flush=True); r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError((name,r.returncode,(log/(name+'.log')).read_text()[-1300:]))
    mark(f'{name} {time.monotonic()-t:.1f}s')
def pool(tasks,n=3):
    with cf.ThreadPoolExecutor(n) as ex:
        jobs=[ex.submit(*x) for x in tasks]
        for f in cf.as_completed(jobs): f.result()
paths={'base':base,'foreign':foreign}
def train(label,kind,seed,cycles,steps,attsteps,start=base,lr=.0006,entropy=.03,additional=(),last=4):
    src=trained/label; dest=paths[label]
    if dest.exists():return
    games=1024 if kind=='self' else 2048
    variant=['--population',{'focused':'varied','multistyle':'diverse'}.get(kind,kind)]
    if kind not in ('self','history'):variant+=['--policy',tab]
    if kind in ('focused','multistyle'):variant+=['--focus']
    call(label,'league','--from-model',start,'--device','cuda','--cycles',cycles,'--cycle',steps,'--seed',seed,'--games',games,'--minibatch',8192,'--lr',lr,'--entropy',entropy,'--exploiter-updates',attsteps,'--exploiter-games',2048,'--exploiter-minibatch',4096,'--exploiter-lr',.0006,'--dev-games',2048,*variant,*additional,'--out',src)
    state=json.loads((src/'state.json').read_text());assert state['cycle']==cycles and all(c['done'] for c in state['history'])
    for item in state['history']:
        p=Path(item['policy']); rows=[json.loads(l) for l in (p.parent/'metrics.jsonl').read_text().splitlines()]
        assert len(rows)==steps
        item['decisions']=sum(q['learner_decisions'] for q in rows);item['caps']=sum(q['unfinished']+q.get('sparring',{}).get('unfinished',0) for q in rows)
        item['id']=fp(p)
    (run/(label+'.meta')).write_text(json.dumps(state,indent=2))
    call('avg-'+label,'average','--league',src,'--last',min(last,cycles),'--out',dest)
    assert dest.is_file()
def match(label,opponent,seed,games=8192):
    name=f'{label}_{opponent}'; dst=run/(name+'.json')
    if dst.exists():
        try: json.loads(dst.read_text());return
        except json.JSONDecodeError:dst.rename(dst.with_suffix('.failed'))
    rivals=['--against','shifting,reactive,mixed','--policy',tab] if opponent=='transfer' else ['--against','checkpoint','--opponent',paths[opponent]]
    call(name,'run','evaluate','main','--model',paths[label],'--device','cuda','--seed',seed,'--games',games,'--parallel',2048,'--turn-limit',400,'--retries',*rivals,'--out',dst)
    b=json.loads(dst.read_text()); assert b['model_id']==fp(paths[label]) and b['split']=='dev'
    for m in b['matchups'].values():assert 'behavior' in m and m['starts']==games
def attack(label,seed,steps,starts=8192,source=base):
    name=f'attack-{label}-{seed}'; dst=run/name
    if (dst/'report.json').exists():return
    if dst.exists():dst.rename(trained/(name+'.partial-'+str(int(time.time()))))
    call(name,'response','--start',source,'--target',paths[label],'--device','cuda','--seed',seed,'--updates',steps,'--games',2048,'--minibatch',4096,'--lr',.0006,'--eval-every',steps,'--dev-games',starts,'--out',dst)
    report=json.loads((dst/'report.json').read_text());assert report['target_id']==fp(paths[label]) and report['checks'][-1]['update']==steps

def grade(labels,seed,attack_seeds,updates,games=8192,full=True):
    contestants=['base',*labels]; (run/'ids').write_text(json.dumps({k:fp(v) for k,v in paths.items()},indent=2))
    jobs=[(match,k,p,seed,games) for k in contestants for p in ('base','foreign','transfer')]
    jobs.extend((match,'base',k,seed,games) for k in labels)
    if full:jobs.extend((match,k,j,seed,games) for k,j in itertools.permutations(labels,2))
    pool(jobs);signal('scores');mark('crossplay finished')
    for s in attack_seeds:
        pool([(attack,k,s,updates,games) for k in contestants]);signal('attack'+str(s));mark('attacks '+str(s)+' done')

def launch(tasks):
    labels=[task[1] for task in tasks];paths.update({name:run/(name+'.pt') for name in labels})
    pool(tasks);signal('trained');mark('all weights frozen');return labels
if phase=='screen':
    tasks=[(train,k+str(s),k,s,6,96,64) for s in [71,72] for k in ['focused','diverse','varied','history','self']]
    grade(launch(tasks),4201,[4202,4203],128)
else:
    exec((root/(phase+'.py')).read_text())
mark('done');signal('done')
