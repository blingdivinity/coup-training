# The scratch arms of kick.sh again. With entropy .01 from random weights their policies collapsed (entropy ~.1, up to 9% unfinished games) within 250 updates.
# Now stage 1 is 1,536 updates at entropy .03, as in every earlier strong self-play run; then today's recipe for 4,608. Same weights, seeds, rivals for both arms. Total 6,144 to fit the night.
# Judged at 6,144: two rounds against ordinary, >= 1 point. Coached arms are also graded at 6,144.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/kick; T=/root/study/kicktraining; cp /root/kick2.sh $R/; cd /root/kick/lab/train
A="--method ppo --device cuda --games 1024 --minibatch 8192 --meta-games 128 --interval 96 --joint --spar-pool 14"
arm(){ n=$1 start=$2
 python -u algorithms.py $A --from-model $R/fresh-$start.pt --seed 1391 --updates 1536 --lr .0006 --entropy .03 --spar /root/league14/*.pt --spar-share .25 --out $T/$n-a > /root/kick-$n-a.log 2>&1 || return 1
 python -u algorithms.py $A --from-model $T/$n-a/policy-1536.pt --seed 1392 --updates 4608 --lr .0004 --entropy .003 --magnet .3 --magnet-rate .005 --spar /root/league14/*.pt --spar-share .5 --out $T/$n-b > /root/kick-$n-b.log 2>&1; }
arm scratch2-plain plain & arm scratch2-think think &
grade(){ u=$1; for n in scratch2-plain scratch2-think; do if (( u <= 1536 )); then d=$T/$n-a v=$u; else d=$T/$n-b v=$((u-1536)); fi; while [ ! -f $d/policy-$v.pt ]; do pgrep -f "$T/$n-" > /dev/null || { sleep 30; pgrep -f "$T/$n-" > /dev/null || break; }; sleep 20; done; [ -f $d/policy-$v.pt ] || continue
 python - $d $v $R/$n-$u.pt <<'PY'
import sys
from pathlib import Path
from average import average
from run import read_checkpoint as r,write_checkpoint as w
d,v=sys.argv[1],int(sys.argv[2]);w(Path(sys.argv[3]),average([r(f'{d}/policy-{k}.pt')for k in range(v-288,v+1,96)]))
PY
 for s in 8101 8102 8103 8104; do python /root/up2/lobby2k.py --seed $s --model $R/$n-$u.pt --out $R/$n-$u-$s.json; done
 case $n in *think) python rounds.py --model $R/$n-$u.pt --measure 256 --seed 7 --device cuda > $R/usage-$n-$u.json;; esac; done; echo done > /root/kick2-$u; }
for u in 1536 3072 4608 6144; do grade $u; done; wait
for s in 5804 5805; do for n in scratch2-plain scratch2-think; do M=$R/$n-6144.pt; [ -f $M ] && python -u response.py --start $M --target $M --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out $R/attack-$n-$s & done; wait; done; echo done > /root/kick2-attacked
