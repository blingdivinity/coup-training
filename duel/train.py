import json,sys,time,argparse
from copy import deepcopy
from pathlib import Path
from relay import Relay
import numpy as np,torch
from average import average
from batch import Batch
from joint import Joint
from ppo import update
from run import load,restore,read_checkpoint,write_checkpoint
from sparring import Sparring
p=argparse.ArgumentParser();p.add_argument('--start',required=True);p.add_argument('--rivals',nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--seed',type=int,required=True);p.add_argument('--updates',type=int,default=1152);p.add_argument('--interval',type=int,default=96);p.add_argument('--games',type=int,default=1024);p.add_argument('--lr',type=float,default=.0004);p.add_argument('--device',default='cuda')
a=p.parse_args();torch.set_num_threads(1);init,shuffle,deals,act=np.random.SeedSequence(a.seed).generate_state(4).tolist();torch.manual_seed(init);rng=np.random.default_rng(shuffle)
src=load(a.start);net=lambda s:restore(s,a.device,'main',4);model=Relay(net(src),net(src)).eval();magnet=deepcopy(model).eval();magnet.late.requires_grad_(False)
riv=[load(f)for f in a.rivals];frozen=[net(r).eval().requires_grad_(False)for r in riv];opt=torch.optim.Adam(model.late.parameters(),lr=a.lr);a.out.mkdir(parents=True)
keep={k:src[k]for k in('format','rules','observation','players','architecture')};before=[q.clone()for q in model.early.parameters()]
(a.out/'run.json').write_text(json.dumps(dict(source_id=src['artifact_id'],spar_ids=[r['artifact_id']for r in riv],seed=a.seed,updates=a.updates,lr=a.lr,games=a.games)))
half=a.games//2
with Batch(seed=deals,parallel=a.games)as sim,Sparring(frozen,a.games,a.seed,tables=half,mixed=True)as sp,(a.out/'metrics.jsonl').open('x')as log:
 J=Joint(sp);t0=time.time()
 for u in range(1,a.updates+1):
  t=time.time();data,info,spar=J.step(sim,model,u,half,act,supervise=True)
  m=update(model,opt,data,rng,minibatch=8192,entropy_weight=.003,belief_weight=.01,magnet=magnet,magnet_weight=.3)
  with torch.no_grad():torch._foreach_lerp_(list(magnet.late.parameters()),list(model.late.parameters()),.005)
  log.write(json.dumps(dict(update=u,step_s=time.time()-t,turns=info['turns'],sparring=spar,rows=len(data.choice),**m))+'\n');log.flush()
  if u%a.interval==0:write_checkpoint(a.out/f'policy-{u}.pt',dict(keep,update=u,duel_specialist=True,weights=model.late.state_dict()))
assert all(torch.equal(x,y)for x,y in zip(before,model.early.parameters()));print('early network unchanged',flush=True)
for u in range(4*a.interval,a.updates+1,2*a.interval):write_checkpoint(a.out/f'mean-{u}.pt',average([read_checkpoint(a.out/f'policy-{v}.pt')for v in range(u-3*a.interval,u+1,a.interval)]))
