#!/bin/bash
#SBATCH --job-name=S6_final
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S6/logs/%x_%j.out
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export OMP_NUM_THREADS=4
S6=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S6; REPO=/home/sebasmos/orcd/pool/code/quantum/_wt_n5
cd $S6
python -u s6_aggregate.py 1000 | tee logs/final_last.txt
md5sum -c checksums.md5 > logs/md5check.txt 2>&1; echo "md5 rc=$?"; tail -1 logs/md5check.txt
cd $REPO
for i in 1 2 3 4 5; do
  git add -f results/2026-11_method_larger_n/S6 && git commit -q -m "S6: aggregation, README_S6, REPRODUCE, checksums (automatic finaliser)" -- results/2026-11_method_larger_n/S6 && break; sleep 20
done
GIT_TERMINAL_PROMPT=0 timeout 120 git -c credential.https://github.com/.helper=store push origin HEAD:method/larger-n 2>&1 | tail -2 || echo "PUSH_FAILED (compute node has no outbound?): push from a login node"
git log --oneline | head -1
cd $S6
if grep -q "^incomplete" logs/final_last.txt; then
  n=$(cat ~/orcd/pool/s5_scale/s6_followups 2>/dev/null || echo 0)
  if [ "$n" -lt 4 ]; then
    echo $((n+1)) > ~/orcd/pool/s5_scale/s6_followups
    a=$(sbatch --parsable --partition=mit_preemptable --gres=gpu:a100:1 --export=ALL,ORDER=asc s6_sel.sbatch)
    b=$(sbatch --parsable --partition=mit_preemptable --gres=gpu:a100:1 --dependency=afterany:$a s6_worker.sbatch)
    sbatch --partition=mit_normal,mit_preemptable --dependency=afterany:$a:$b s6_final.sbatch
  fi
fi
