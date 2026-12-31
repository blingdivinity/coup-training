# The first 11x copy was hardest to exploit for its strength at step 4,608. Same two attackers on the second copy at that step.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/copy; cp /root/copymid.sh $R/; cd /root/kick/lab/train; M=$R/wide4b-4608.pt
for s in 5804 5805; do python -u response.py --start $M --target $M --device cuda --seed $s --updates 160 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --out $R/attack-wide4bx4608-$s & done; wait; echo done > /root/copymid-attacked
