# Lobby v2: one seat against a table drawn evenly from seven strong bots with different styles. Never train on them, never tune against them.
# Everyone at the table setting (1.5). Fresh development deals; every candidate meets the same deals, seats and draws.
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,'/root/next/lab/train')
from argparse import Namespace
import numpy as np,torch
from run import any_policy,read_checkpoint,fingerprint
from batch import Batch
from rollout import Population,evaluate
p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--out');p.add_argument('--seed',type=int,required=True);p.add_argument('--sharpness',type=float,default=1.5);a=p.parse_args()
torch.set_num_threads(1);ns=Namespace(variant='main',device='cuda',players=4);load=lambda f:any_policy(ns,read_checkpoint(f)).to('cuda').eval()
folder=Path(__file__).parent/'lobby2';want=dict(reversed(l.split())for l in (folder/'MANIFEST').read_text().splitlines());files=sorted(want)
assert len(files)==7 and all(fingerprint(folder/f)==want[f]for f in files);me=fingerprint(a.model);assert me not in want.values(),'a lobby member cannot be graded in it'
field=Population([load(folder/f)for f in files],[1/7]*7).eval();games,seed=16384,a.seed;draw=seed^0x53edb170
with Batch(split='dev',seed=seed,rotate=True,parallel=2048,turn_limit=400) as sim:r=evaluate(sim,load(a.model),games,draw,opponent=field,sharpness=a.sharpness,opponent_sharpness=1.5,retries=True,stacked=True)
slots=field.seats(0,games,4,draw,True);won=np.array(r['winners'])==np.arange(games)%4;rival=np.arange(games)[:,None]%4!=np.arange(4)
by={f[:-3]:float(won[((slots==i)&rival).any(1)].mean())for i,f in enumerate(files)}
json.dump(dict(seed=a.seed,model=me,lobby=want,sharpness=a.sharpness,with_rival=by,match=r),open(a.out,'w'))
