# The user's idea: can swapping between versions make the bot harder to exploit? Each target seat secretly draws one version per game and keeps it.
# mix4 = both 11x copies at 4,608 and 7,680; early2 = both at 4,608. Same attack as always (160 updates, sharpness 1). Seed 5804 starts as the first copy at 4,608, 5805 as the second copy at 4,608.
# Compare with each version attacked alone: 29.3/28.8, 30.0/27.0 (4,608), 32.7/32.2, 30.5/35.9 (7,680): average 28.8 early, 32.8 late, 30.8 all.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/mix; mkdir -p $R; cp /root/mix.sh $R/; cd /root/deep/lab/train
python - <<'PY' || exit 1
from pathlib import Path
from algorithms import MIXTURE_FORMAT
from run import read_checkpoint as r,write_checkpoint as w,fingerprint
C='/root/study/copy/wide4b-';B={'first-4608':'/root/wide4-4608.pt','second-4608':C+'4608.pt','first-7680':'/root/first-7680.pt','second-7680':C+'7680.pt'}
S={k:r(p)for k,p in B.items()};keep=('format','rules','observation','players','architecture')
for name,m in(('mix4',list(B)),('early2',['first-4608','second-4608'])):
 a=S[m[0]];w(Path(f'/root/study/mix/{name}.pt'),dict({k:a[k]for k in keep},format=MIXTURE_FORMAT,probabilities=[1/len(m)]*len(m),members=[dict({k:S[x][k]for k in keep},weights=S[x]['weights'])for x in m],versions=m,sources=[S[x]['artifact_id']for x in m]));print(name,m)
PY
go(){ python -u response.py --target $R/$1.pt --start $3 --device cuda --seed $2 --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --stacked --out $R/attack-$1-$2; }
go mix4 5804 /root/wide4-4608.pt & go early2 5804 /root/wide4-4608.pt & wait; go mix4 5805 /root/study/copy/wide4b-4608.pt & go early2 5805 /root/study/copy/wide4b-4608.pt & wait; echo done > /root/mix-attacked
