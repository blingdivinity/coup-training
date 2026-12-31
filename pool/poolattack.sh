# Safety check before the 14-rival setting becomes the default: the same two attack seeds that gave 26.2 and 30.7 on the 4x bot it started from.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; cp /root/poolattack.sh /root/study/pool/
while [ ! -f /root/think-scored ]; do sleep 10; done
cd /root/next/lab/train; T=/root/study/pool/all14.pt
for s in 5804 5805; do python -u response.py --start $T --target $T --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out /root/study/pool/attack-all14-$s & done; wait; echo done > /root/pool-attacked
