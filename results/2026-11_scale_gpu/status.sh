#!/bin/bash
# status of experiment K-GPU: done tasks, failures, queue
cd /orcd/pool/005/sebasmos/code/QML-MedImage/results/2026-11_scale_gpu
d=$(ls kernels/*/*/*/done.json 2>/dev/null | wc -l)
e=$(grep -l "Traceback\|cutensornet load failed\|python exit [1-9]" logs/task_*.log 2>/dev/null | tr "\n" " ")
r=$(squeue -h -u $USER -n kgpu -t R -o "%i" | wc -l); p=$(squeue -h -u $USER -n kgpu -t PD -o "%i" | wc -l)
echo "$(date +%H:%M) done=$d running=$r pending=$p errors=[$e]"
