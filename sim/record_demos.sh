#!/bin/bash
# re-record the four demo runs for viewer/sim.html
cd "$(dirname "$0")"
run() { .venv/bin/python lane_sim.py --lane "$1" $2 --each 2 --mu 0.35 --seed 5 --lip 0 --record "../viewer/simdata/$3.json" > "results_rec_$3.txt" 2>&1; }
run M3 "" M3_floor & run M3 --pads M3_pads & run M6 "" M6_floor & run M6 --pads M6_pads &
wait
for f in results_rec_*.txt; do echo "== $f"; grep -v '^recorded' "$f"; done
