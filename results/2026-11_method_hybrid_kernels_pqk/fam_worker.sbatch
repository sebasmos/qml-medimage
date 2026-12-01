#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=03:00:00
#SBATCH --constraint=rocky8
#SBATCH --requeue
#SBATCH --job-name=hk_famw
#SBATCH --exclude=node1700,node1801,node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5603,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/famw_%j.log
# Follow-up F1 worker: ONE GPU, $ENT_LOOPS (default 3) task loops on it (fam_loop.sh: a task is about one third GPU and two thirds single-threaded host work, so loops share
# the GPU and the 4 cores). Loops stop claiming tasks 10 minutes before the Slurm time limit. Driver: $ENT_DRIVER (default run_entangling_tfi.py).
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
tl_seconds() {   # Slurm time limit [D-]HH:MM:SS or MM:SS to seconds
  local t=$1 d=0 h=0 m=0 s=0 a b c
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r a b c <<< "$t"
  if [ -n "$c" ]; then h=$a; m=$b; s=$c; else m=$a; s=$b; fi
  echo $(( ((10#$d * 24 + 10#$h) * 60 + 10#$m) * 60 + 10#$s ))
}
LIMIT=$(tl_seconds "$(squeue -h -j $SLURM_JOB_ID -o %l 2>/dev/null)" 2>/dev/null); [ -z "$LIMIT" ] || [ "$LIMIT" -lt 900 ] && LIMIT=1800
DEADLINE=$(( $(date +%s) + LIMIT - 600 ))
K=${ENT_LOOPS:-3}
echo "worker job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) limit=${LIMIT}s loops=$K deadline=$DEADLINE driver=${ENT_DRIVER:-run_entangling_tfi.py}"
for i in $(seq 1 $K); do
  bash -l fam_loop.sh L$i $DEADLINE &
  sleep 20      # stagger the loops so they do not claim the same first task or start their GPU phases together
done
wait
echo "worker end=$(date)"
