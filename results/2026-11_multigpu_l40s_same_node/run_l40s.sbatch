#!/bin/bash
#SBATCH --job-name=QE8_l40sx4
#SBATCH --partition=mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_multigpu_l40s_same_node/logs/%x_%j.log
# Same-node multi-GPU series on L40S: run_x14.sbatch of 2026-11_multigpu_h200_same_node with the folder, the job name and the time limit changed.
# ONE allocation of the GPUs on ONE node runs every listed run back to back, so 1, 2 and 4 GPUs share the node.
# RUNS items are g:q:n:rep (g GPUs, q qubits, n points, repetition). Records go to $ROOT/<node>/results.jsonl, one folder
# per node: a requeue after a preemption that lands on the same node resumes (tags already recorded are skipped); a requeue
# on another node starts a new, separate series, so runs of two nodes are never mixed.
# Submit lines: submit.sh. Variables: TAGP (tag prefix), ROOT (out or smoke), RUNS, WANT (substring the GPU name must contain; empty = no check).
set -u
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_multigpu_l40s_same_node
ENVP=/home/sebasmos/.conda/envs/qml-medimage
cd $D || exit 2
H=$(hostname -s)
OUTD=${ROOT:-out}/$H
mkdir -p $OUTD logs
NV=$ENVP/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$ENVP/lib/python3.11/site-packages/cuquantum/lib:$ENVP/lib:${LD_LIBRARY_PATH:-}
export PATH=$ENVP/bin:$PATH
echo "job $SLURM_JOB_ID host $H restart ${SLURM_RESTART_COUNT:-0} cpus ${SLURM_CPUS_ON_NODE:-?} $(date '+%F %T')"
nvidia-smi --query-gpu=index,name --format=csv,noheader
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
if [ -n "${WANT:-}" ]; then
  NOK=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c "$WANT")
  if [ "$NOK" -ne "$NGPU" ]; then echo "ERROR: GPU names do not all contain $WANT"; exit 3; fi
fi
fail=0
for it in $RUNS; do
  IFS=: read g q n rep <<< "$it"
  tag=${TAGP}_q${q}_n${n}_g${g}_rep${rep}
  if [ -f $OUTD/results.jsonl ] && grep -q "\"tag\": \"$tag\"" $OUTD/results.jsonl; then echo "skip $tag"; continue; fi
  CV=$(seq -s, 0 $((g-1)))
  ok=0
  for attempt in 1 2; do
    echo "== $tag on $H GPUs $CV attempt $attempt $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$CV $ENVP/bin/mpirun -np $g $ENVP/bin/python -u bench_mpi.py --n $n --q $q --tag $tag --out $OUTD
    rc=$?
    if [ $rc -eq 0 ] && grep -q "\"tag\": \"$tag\"" $OUTD/results.jsonl 2>/dev/null; then ok=1; break; fi
    echo "run $tag attempt $attempt failed, exit code $rc"
  done
  if [ $ok -ne 1 ]; then fail=1; echo "ERROR: $tag failed twice, stopping"; break; fi
done
if [ $fail -ne 0 ]; then exit 1; fi
NREC=$(wc -l < $OUTD/results.jsonl)
echo "records on $H: $NREC"
echo "job $SLURM_JOB_ID node $H records $NREC finished $(date '+%F %T')" > $OUTD/COMPLETE
echo "finished $(date '+%F %T')"
