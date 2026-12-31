# Does meeting all 14 rivals every update (instead of 3) help? Two arms from the 4x bot, same seed, deals and settings; only --spar-pool differs. 768 updates each.
# Decision fixed beforehand: advance if all-14 beats the control by at least 1 point over the four fresh deal sets.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/pool; T=/root/study/pooltraining; mkdir -p $R $T; cp /root/pool.sh $R/; cd /root/pool/lab/train
python -c 'from batch import build;build()'
arm(){ n=$1; shift; python -u algorithms.py --method ppo --from-model /root/study/longer/long4608.pt --seed 1291 --device cuda --games 1024 --updates 768 --interval 96 --minibatch 8192 --meta-games 128 --lr .0004 --entropy .003 --magnet .3 --magnet-rate .005 --spar /root/league14/*.pt --spar-share .5 --joint "$@" --out $T/$n > /root/pool-$n.log 2>&1; }
arm control & arm all14 --spar-pool 14 & wait
python - <<'PY'
from average import average
from run import read_checkpoint as r,write_checkpoint as w
for k in('control','all14'):w(f'/root/study/pool/{k}.pt',average([r(f'/root/study/pooltraining/{k}/policy-{v}.pt')for v in(480,576,672,768)]))
PY
echo done > /root/pool-trained
for s in 8101 8102 8103 8104; do for k in control all14; do python /root/up2/lobby2s.py --seed $s --model $R/$k.pt --out $R/$k-$s.json; done; done; echo done > /root/pool-scored
