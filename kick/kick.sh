# Fresh networks: early-fading coach against scratch, ordinary brain against two thinking rounds. One seed for all, so shared weights, deals and settings match.
# Stage 1, 768 updates: LR .0006, entropy .01, a quarter of the tables with rivals; coached arms also get KL to the 4x bot, 1 -> 0.
# Stage 2, 6,912 updates: today's recipe (LR .0004, entropy .003, pull .3, half the tables with rivals). All 14 rivals throughout. Fresh optimizer in stage 2 for all.
# Fixed beforehand: two rounds must beat the ordinary brain of the same start by >= 1 point on four fresh deal sets. Under 1% use of the rounds at 1,536 = architecture not used, no verdict on depth.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/kick; T=/root/study/kicktraining; mkdir -p $R $T; cp /root/kick.sh $R/; cd /root/kick/lab/train
COACH=/root/study/longer/long4608.pt; A="--method ppo --device cuda --games 1024 --minibatch 8192 --meta-games 128 --interval 96 --joint --spar-pool 14"
[ -f $R/fresh-plain.pt ] || python fresh.py --like $COACH --seed 71 --out $R/fresh-plain.pt || exit 1
[ -f $R/fresh-think.pt ] || python fresh.py --like $COACH --rounds 2 --seed 71 --out $R/fresh-think.pt || exit 1
arm(){ n=$1 start=$2; shift 2
 python -u algorithms.py $A --from-model $R/fresh-$start.pt --seed 1391 --updates 768 --lr .0006 --entropy .01 --spar /root/league14/*.pt --spar-share .25 "$@" --out $T/$n-a > /root/kick-$n-a.log 2>&1 || return 1
 python -u algorithms.py $A --from-model $T/$n-a/policy-768.pt --seed 1392 --updates 6912 --lr .0004 --entropy .003 --magnet .3 --magnet-rate .005 --spar /root/league14/*.pt --spar-share .5 --out $T/$n-b > /root/kick-$n-b.log 2>&1; }
C="--coach $COACH --coach-weight 1 --coach-fade 768"
arm coach-plain plain $C & arm coach-think think $C & arm scratch-plain plain & arm scratch-think think &
grade(){ u=$1; for n in coach-plain coach-think scratch-plain scratch-think; do f=$T/$n-b/policy-$((u-768)).pt; while [ ! -f $f ]; do pgrep -f "$T/$n-" > /dev/null || break; sleep 20; done; [ -f $f ] || continue
 python - $n $u <<'PY'
import sys
from pathlib import Path
from average import average
from run import read_checkpoint as r,write_checkpoint as w
n,u=sys.argv[1],int(sys.argv[2]);w(Path(f'/root/study/kick/{n}-{u}.pt'),average([r(f'/root/study/kicktraining/{n}-b/policy-{v}.pt')for v in range(u-768-288,u-767,96)]))
PY
 for s in 8101 8102 8103 8104; do python /root/up2/lobby2k.py --seed $s --model $R/$n-$u.pt --out $R/$n-$u-$s.json; done
 case $n in *think) python rounds.py --model $R/$n-$u.pt --measure 256 --seed 7 --device cuda > $R/usage-$n-$u.json;; esac; done; echo done > /root/kick-$u; }
for u in 1536 3072 4608 6144 7680; do grade $u; done; wait; echo done > /root/kick-done
