# Grades and attacks the taught arm alone: the untaught twin was frozen (SIGSTOP) on the user's suggestion so that this one runs faster. Same scores, seeds and gates as deep.sh.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/deep; T=/root/study/deeptraining; cp /root/deepgrade.sh $R/; cd /root/deep/lab/train; n=taught
for u in 1536 3072 4608; do f=$T/$n-b/policy-$((u-768)).pt; while [ ! -f $f ]; do pgrep -f "$T/$n-" > /dev/null || { sleep 30; pgrep -f "$T/$n-" > /dev/null || break; }; sleep 15; done; [ -f $f ] || continue
 python - $n $u <<'PY'
import sys
from pathlib import Path
from average import average
from run import read_checkpoint as r,write_checkpoint as w
n,u=sys.argv[1],int(sys.argv[2]);w(Path(f'/root/study/deep/{n}-{u}.pt'),average([r(f'/root/study/deeptraining/{n}-b/policy-{v}.pt')for v in range(u-768-288,u-767,96)]))
PY
 for s in 8101 8102 8103 8104; do python /root/up2/lobby2d.py --seed $s --model $R/$n-$u.pt --out $R/$n-$u-$s.json; done; python rounds.py --model $R/$n-$u.pt --measure 256 --seed 7 --device cuda > $R/usage-$n-$u.json; echo done > /root/deep-$u; done
M=$R/$n-4608.pt; for s in 5804 5805; do [ -f $M ] && python -u response.py --start $M --target $M --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out $R/attack-$n-$s & done; wait; echo done > /root/deep-attacked
