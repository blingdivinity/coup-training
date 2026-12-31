# Early look at how exploitable the 11x bot is: its step-4,608 blend, equal-start attackers, same settings and seeds as every other attack.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/big; mkdir -p $R; cp /root/bigattack.sh $R/
while [ ! -f /root/kick-attacked ]; do pgrep -f kickattack.sh >/dev/null || break; sleep 5; done; cd /root/kick/lab/train; M=/root/wide4-4608.pt
for s in 5804 5805; do python -u response.py --start $M --target $M --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out $R/attack-wide4x4608-$s & done; wait; echo done > /root/big-attacked
