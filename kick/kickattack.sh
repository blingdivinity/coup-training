# After the four fresh bots are graded: equal-start attackers, two seeds each, same settings as every earlier attack.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/kick; cp /root/kickattack.sh $R/
while [ ! -f /root/kick-done ]; do sleep 20; done; cd /root/kick/lab/train
for s in 5804 5805; do for n in coach-plain coach-think scratch-plain scratch-think; do T=$R/$n-7680.pt; [ -f $T ] && python -u response.py --start $T --target $T --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out $R/attack-$n-$s & done; wait; done; echo done > /root/kick-attacked
