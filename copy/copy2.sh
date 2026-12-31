# Second copy of the 11x bot from scale.sh on the other GPU: same coach, fade, rivals, schedule and length; new starting weights (72), stage seeds (1491, 1492), deals and draws.
# Question: does the jump repeat? Fixed beforehand: it repeats if this copy beats the old recipe's ceiling (long9216, 36.25) by >= 1 point and both attackers stay at or under 35%.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/copy; T=/root/study/copytraining; mkdir -p $R $T; cp /root/copy2.sh $R/; cd /root/kick/lab/train
COACH=/root/study/longer/long4608.pt; A="--method ppo --device cuda --games 1024 --minibatch 8192 --meta-games 128 --interval 96 --joint --spar-pool 14"; n=wide4b
[ -f $R/fresh-$n.pt ] || python fresh.py --like $COACH --wide 4 --seed 72 --out $R/fresh-$n.pt || exit 1
( python -u algorithms.py $A --from-model $R/fresh-$n.pt --seed 1491 --updates 768 --lr .0006 --entropy .01 --spar /root/league14/*.pt --spar-share .25 --coach $COACH --coach-weight 1 --coach-fade 768 --out $T/$n-a > /root/copy-$n-a.log 2>&1 &&
 python -u algorithms.py $A --from-model $T/$n-a/policy-768.pt --seed 1492 --updates 6912 --lr .0004 --entropy .003 --magnet .3 --magnet-rate .005 --spar /root/league14/*.pt --spar-share .5 --out $T/$n-b > /root/copy-$n-b.log 2>&1 ) &
for u in 1536 3072 4608 6144 7680; do f=$T/$n-b/policy-$((u-768)).pt; while [ ! -f $f ]; do pgrep -f "$T/$n-" > /dev/null || { sleep 30; pgrep -f "$T/$n-" > /dev/null || break; }; sleep 15; done; [ -f $f ] || continue
 python - $n $u <<'PY'
import sys
from pathlib import Path
from average import average
from run import read_checkpoint as r,write_checkpoint as w
n,u=sys.argv[1],int(sys.argv[2]);w(Path(f'/root/study/copy/{n}-{u}.pt'),average([r(f'/root/study/copytraining/{n}-b/policy-{v}.pt')for v in range(u-768-288,u-767,96)]))
PY
 for s in 8101 8102 8103 8104; do python /root/up2/lobby2k.py --seed $s --model $R/$n-$u.pt --out $R/$n-$u-$s.json; done; echo done > /root/copy-$u; done; wait
M=$R/$n-7680.pt; for s in 5804 5805; do [ -f $M ] && python -u response.py --start $M --target $M --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out $R/attack-$n-$s & done; wait; echo done > /root/copy-attacked
