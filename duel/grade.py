# Lobby v2, same deals and draws as always. The early game is the frozen bot's, so duels are reached exactly as often; only winning them can change.
import sys,json
from pathlib import Path
from relay import Relay
import numpy as np,torch
from argparse import Namespace
from batch import Batch
from rollout import Population,evaluate
from run import any_policy,read_checkpoint,load,restore,fingerprint
torch.set_num_threads(1);early,out,*lates=sys.argv[1:];F=Path('/root/up2/lobby2');want=dict(reversed(l.split())for l in(F/'MANIFEST').read_text().splitlines());files=sorted(want)
assert all(fingerprint(F/f)==want[f]for f in files);ns=Namespace(variant='main',device='cuda',players=4)
field=Population([any_policy(ns,read_checkpoint(F/f)).to('cuda').eval()for f in files],[1/7]*7).eval();net=lambda f:restore(load(f),'cuda','main',4)
for late in lates:
 with Batch(split='dev',seed=7921,rotate=True,parallel=2048,turn_limit=400)as sim:r=evaluate(sim,Relay(net(early),net(late)).eval(),16384,7921^0x53edb170,opponent=field,sharpness=1.5,opponent_sharpness=1.5,retries=True,stacked=True)
 name=Path(late).stem;(Path(out)/f'{name}.json').write_text(json.dumps(dict(early=fingerprint(early),late=fingerprint(late),lobby=want,match=r)))
 print('GRADE',name,'wins',round(100*r['win_share'],2),'reaches',round(100*r['reached_duel'],2),'wins duel',round(100*r['won_from_duel'],2),flush=True)
