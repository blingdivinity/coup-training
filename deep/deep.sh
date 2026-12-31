# Thinking inside the 11x brain. Both arms: fresh wide-4 network with two rounds that see the table, same coach, seeds, rivals and schedule as the first 11x bot (scale.sh), 4,608 updates.
# taught: also learns to predict reactions (round one) and card/coin changes (last round), .05 through update 3,072, then fading to 0 at 4,608. untaught: --foresee 0, heads only read.
# Controls: wide4-4608 (39.17; attackers 29.3, 28.8; same seeds) and wide4b-4608 (39.07; 30.0, 27.0).
# Fixed beforehand: taught must beat wide4-4608 by >= 1 point, attackers <= 35 and at most 2 points worse on average than 29.0; beat untaught by >= .5 before the teaching gets credit.
# Stop an arm at 1,536 only if below 31.5 with no improvement over its last 384 updates, or if it collapses.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/deep; T=/root/study/deeptraining; mkdir -p $R $T; cp /root/deep.sh $R/; cd /root/deep/lab/train
COACH=/root/study/longer/long4608.pt; A="--method ppo --device cuda --games 1024 --minibatch 8192 --meta-games 128 --interval 96 --joint --spar-pool 14"
[ -f $R/fresh-deep.pt ] || python fresh.py --like $COACH --wide 4 --rounds 2 --seed 71 --out $R/fresh-deep.pt || exit 1
arm(){ n=$1 w=$2; fade=; [ $w != 0 ] && fade="--foresee-hold 2304 --foresee-fade 1536"
 python -u algorithms.py $A --from-model $R/fresh-deep.pt --seed 1391 --updates 768 --lr .0006 --entropy .01 --spar /root/league14/*.pt --spar-share .25 --coach $COACH --coach-weight 1 --coach-fade 768 --foresee $w --out $T/$n-a > /root/deep-$n-a.log 2>&1 || return 1
 python -u algorithms.py $A --from-model $T/$n-a/policy-768.pt --seed 1392 --updates 3840 --lr .0004 --entropy .003 --magnet .3 --magnet-rate .005 --spar /root/league14/*.pt --spar-share .5 --foresee $w $fade --foresee-from $T/$n-a/foresight-768.pt --out $T/$n-b > /root/deep-$n-b.log 2>&1; }
arm taught .05 & arm untaught 0 &
for u in 1536 3072 4608; do for n in taught untaught; do f=$T/$n-b/policy-$((u-768)).pt; while [ ! -f $f ]; do pgrep -f "$T/$n-" > /dev/null || { sleep 30; pgrep -f "$T/$n-" > /dev/null || break; }; sleep 15; done; [ -f $f ] || continue
 python - $n $u <<'PY'
import sys
from pathlib import Path
from average import average
from run import read_checkpoint as r,write_checkpoint as w
n,u=sys.argv[1],int(sys.argv[2]);w(Path(f'/root/study/deep/{n}-{u}.pt'),average([r(f'/root/study/deeptraining/{n}-b/policy-{v}.pt')for v in range(u-768-288,u-767,96)]))
PY
 for s in 8101 8102 8103 8104; do python /root/up2/lobby2d.py --seed $s --model $R/$n-$u.pt --out $R/$n-$u-$s.json; done; python rounds.py --model $R/$n-$u.pt --measure 256 --seed 7 --device cuda > $R/usage-$n-$u.json; done; echo done > /root/deep-$u; done; wait
for s in 5804 5805; do for n in taught untaught; do M=$R/$n-4608.pt; [ -f $M ] && python -u response.py --start $M --target $M --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out $R/attack-$n-$s & done; wait; done; echo done > /root/deep-attacked
