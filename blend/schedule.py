from pathlib import Path
import os,sys,subprocess,concurrent.futures as cf,hashlib,json,time,itertools,shutil
root=Path('/root'); code=root/'revised'; models=root/'coup/models';base=models/'main-4.pt';tab=models/'policy.bin';foreign=models/'foreign.pt'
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
def algorithm(label,method,seed,fixed,extra=(),steps=None,interval=None):
    dest=trained/label;steps=steps or (128 if fixed else 192);interval=interval or steps//4
    if (dest/'policy.pt').exists():return
    if dest.exists():dest.rename(trained/(label+'.partial-'+str(int(time.time()))))
    cmd=['--fixed'] if fixed else []
    if method=='rnad' and fixed:cmd.extend(['--eta',.005])
    call(label,'algorithms','--method',method,'--from-model',base,'--seed',seed,'--device','cuda','--games',1024,'--updates',steps,'--interval',interval,'--minibatch',8192,'--meta-games',128,*cmd,*extra,'--out',dest)
    stats=[json.loads(line)for line in (dest/'metrics.jsonl').read_text().splitlines()]
    assert len(stats)==steps and sum(m['games'] for m in stats)==1024*steps
    mark(f"{label} learner {sum(s['learner_decisions']for s in stats)} caps {sum(s['unfinished']for s in stats)} seconds {stats[-1]['elapsed_s']:.1f}")

def snapshot(label,method,step,final=False):
    key=label if final else f'{label}x{step}'
    filename='policy.pt' if final else ('mixture' if method in ('psro','uniform') else 'policy')+f'-{step}.pt'
    dest=run/(key+'.pt');paths[key]=dest
    if not dest.exists():shutil.copyfile(trained/label/filename,dest)
    return key

def benchmark(fixed):
    methods=['ppo','rnad','escher']+([] if fixed else ['uniform','psro']);steps=128 if fixed else 192
    labels=[];curves=[]
    for seed in (81,82):
        # Serial on 81 for interpretable wall time; concurrency on 82 for replication.
        jobs=[(algorithm,k+str(seed),k,seed,fixed) for k in methods]
        if seed==81:
            for task in jobs:task[0](*task[1:])
        else:pool(jobs,n=3)
        for k in methods:
            label=k+str(seed);labels.append(snapshot(label,k,steps,True))
            curves.extend(snapshot(label,k,i)for i in range(steps//4,steps,steps//4))
        signal('seed'+str(seed))
    signal('trained');mark('weights frozen')
    for seed in (81,82):
        for k,which in [('ppo','ema'),('rnad','online')]:
            label=k+str(seed);other=which+label;paths[other]=trained/label/f'{which}-{steps}.pt';curves.append(other)
    pool([(match,k,'base',4801,8192)for k in curves])
    if fixed:
        pool([(match,k,j,4801,8192) for k in ['base',*labels] for j in ['base','foreign','transfer']]+[(match,'base',k,4801,8192) for k in labels]);signal('scores')
    else:
        for key in ('uniform','psro'):
            for seed in (81,82):
                k=key+str(seed);paths['last'+k]=trained/k/f'policy-{steps}.pt'
        pool([(match,k,j,4801,8192)for k in paths if k.startswith('last')for j in ('base','foreign')])
        grade(labels,4801,[4802,4803],128,games=8192,full=False)
    (run/'ids').write_text(json.dumps({k:fp(v) for k,v in paths.items()},indent=2))

if phase in ('fixed','methods'):
    benchmark(phase=='fixed')
else:
    exec((root/(phase+'.py')).read_text())
mark('done');signal('done')
