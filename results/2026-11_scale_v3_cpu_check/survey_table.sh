#!/bin/bash
# survey_table.sh: one line per finished survey job, read from the job logs (login node, from the clone root).
# usage: bash results/2026-11_scale_v3_cpu_check/survey_table.sh > results/2026-11_scale_v3_cpu_check/survey_families.csv
LOGS=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs
echo "shape,host,cpu,L2,numpy_avx512_features,kernel_numpy_openblas,kernel_scipy_openblas,family,native_task14,native_task55,skylakex_task14,skylakex_task55,avx2paths_task14,avx2paths_task55"
for f in "$LOGS"/survey_*.log; do
  grep -q "^end=" "$f" || continue
  shape=$(grep -m1 "^shape=" "$f" | sed 's/ host.*//; s/shape=//')
  host=$(grep -m1 "^shape=" "$f" | sed 's/.*host=//; s/ start.*//')
  cpu=$(grep -m1 "^cpu:" "$f" | sed 's/^cpu: //; s/ | L2.*//; s/,/ /g')
  l2=$(grep -m1 "^cpu:" "$f" | sed 's/.*| L2: //; s/ | L3.*//')
  feat=$(grep -m1 "^cpu:" "$f" | sed 's/.*numpy AVX-512 features: //' | tr ' ' '\n' | grep "AVX512_" | tr '\n' ' ' | sed 's/ $//')
  kn=$(grep -m1 "^KERNELS native" "$f" | sed 's/.*libscipy_openblas64_=//; s/|.*//')
  ks=$(grep -m1 "^KERNELS native" "$f" | sed 's/.*libscipy_openblas=//')
  case "$ks" in Haswell|Zen) fam=haswell ;; Cooperlake|SapphireRapids) fam=cooperlake ;; SkylakeX) fam=skylakex ;; *) fam=unknown ;; esac
  g() { grep "^SIG|.*|$1|$2" "$f" | cut -d'|' -f7 | head -1; }
  echo "$shape,$host,$cpu,$l2,${feat:-none},$kn,$ks,$fam,$(g native train_only),$(g native transductive),$(g skylakex train_only),$(g skylakex transductive),$(g avx2paths train_only),$(g avx2paths transductive)"
done | sort -t, -k8,8 -k3,3 -k1,1
