#!/bin/bash
# IRASim Bridge release (33 GB tarball); keeps only the test/val splits (~3.2 GB). 16 parallel range requests.
set -e
source "$(dirname "$0")/env.sh"
URL=https://lf-robot-opensource.bytetos.com/obj/lab-robot-public/opensource_IRASim_v1/bridge_train_data.tar.gz
SIZE=33108454502; N=16; CH=$(( (SIZE + N - 1) / N ))
mkdir -p $WM_WORK/data/parts && cd $WM_WORK/data/parts
for i in $(seq 0 $((N-1))); do
  s=$((i*CH)); e=$(( (i+1)*CH - 1 )); [ $e -ge $SIZE ] && e=$((SIZE-1))
  ( for try in 1 2 3 4 5 6; do
      have=$(stat -c %s p$(printf %02d $i) 2>/dev/null || echo 0); want=$((e-s+1))
      [ "$have" -ge "$want" ] && break
      curl -s --retry 5 -r $((s+have))-$e "$URL" >> p$(printf %02d $i)
    done ) &
done
wait
total=$(cat p* | wc -c); [ "$total" -eq "$SIZE" ] || { echo "size mismatch $total"; exit 1; }
cd $WM_WORK/data && cat parts/p* | tar -xz --wildcards '*/test/*' '*/val/*' && rm -rf parts
