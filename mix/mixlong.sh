# Is the mix truly hard to exploit, or do attackers just need longer against it? Three times the usual training (480 updates), graded at 160, 320 and 480.
# mix4 against the control: the first 11x copy at 4,608 alone (the menu bot). Same start (that bot), seed and settings for both. Fixed beforehand: the mix passes if its attacker ends at 28% or less.
source /root/native; export PATH=/root/coup/venv/bin:/root/node/bin:/root/.cargo/bin:$PATH OMP_NUM_THREADS=1; R=/root/study/mix; cp /root/mixlong.sh $R/; cd /root/deep/lab/train
go(){ python -u response.py --target $1 --start /root/wide4-4608.pt --device cuda --seed 5807 --updates 480 --games 2048 --minibatch 4096 --lr .0006 --eval-every 160 --dev-games 8192 --stacked --out $R/long-$2; }
go $R/mix4.pt mix4 & go /root/wide4-4608.pt single & wait; echo done > /root/mixlong-done
