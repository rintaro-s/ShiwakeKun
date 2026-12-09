#!/bin/bash
# one screw per run so a jam does not hide the others
cd "$(dirname "$0")"
for t in 0.1 0.5; do for mu in 0.15 0.35; do for L in 10 12 16 20 25 30 40 50; do
  echo ".venv/bin/python lane_sim.py --each 1 --lengths $L --mu $mu --tmax $t > out/L${L}_mu${mu}_t${t}.txt 2>&1"
done; done; done | xargs -P 8 -I{} sh -c "{}"
grep -h -A1 "^correct" out/*.txt >/dev/null
for f in out/*.txt; do echo "$(basename $f .txt)  $(grep '^correct' $f | cut -c1-60)  $(grep 'L=' $f | sed 's/  */ /g')"; done
