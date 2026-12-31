# Does thinking about each move in rounds help? One and two rounds share weights and start; both begin as the 4x bot exactly. Control: /root/study/pool/control.pt (same start, seed, deals, settings, 768 updates).
# Decision fixed beforehand: two rounds must beat the control by at least 1 point AND one round by at least 0.5 over the four fresh deal sets.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/think; T=/root/study/thinktraining; mkdir -p $R $T; cp /root/think.sh $R/; cd /root/think/lab/train
while [ ! -f /root/pool-trained ]; do pgrep -f /root/pool.sh >/dev/null || pgrep -f pool.sh >/dev/null || break; sleep 10; done
arm(){ python -u algorithms.py --method ppo --from-model /root/think-start$1.pt --seed 1291 --device cuda --games 1024 --updates 768 --interval 96 --minibatch 8192 --meta-games 128 --lr .0004 --entropy .003 --magnet .3 --magnet-rate .005 --spar /root/league14/*.pt --spar-share .5 --joint --out $T/rounds$1 > /root/think-rounds$1.log 2>&1; }
arm 1 & arm 2 & wait
python - <<'PY'
from average import average
from run import read_checkpoint as r,write_checkpoint as w
for k in('rounds1','rounds2'):w(f'/root/study/think/{k}.pt',average([r(f'/root/study/thinktraining/{k}/policy-{v}.pt')for v in(480,576,672,768)]))
PY
echo done > /root/think-trained
for s in 8101 8102 8103 8104; do for k in rounds1 rounds2; do python /root/up2/lobby2t.py --seed $s --model $R/$k.pt --out $R/$k-$s.json; done; done; echo done > /root/think-scored
