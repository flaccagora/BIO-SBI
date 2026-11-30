#!/bin/bash
# Strong-sampler reruns (run.py --strong) of the NUTS runs with max rank R-hat > 1.05 or bulk
# ESS < 100. Two runners of 2 workers x 4 threads share the job list (locks): the first
# starts now, the second when the pilot rerun has finished (16 threads in all).
cd "$(dirname "$0")/../.." || exit 1
LOG=/home/matteo/BIO-SBI/results/exact_gw/death_free/logs
RUNS="M:free:T1_ref,D0:nodeath:P4,M:free:T4_slowA,D0:free:P3,S0:noswitch:P3,D0:nodeath:P3,\
D0:nodeath:P2,M:free:P3,orig:free:T3_Bdiv,D0:free:P1,orig:free:T5_C7,S0:free:P4,\
D0:nodeath:P1,S0:free:P1,S0:free:P2,S0:noswitch:P1,S0:noswitch:P4,orig:free:P4,\
M:free:P1,orig:free:P2"
run() {
  uv run python scripts/death_free/run.py nuts --strong --runs $RUNS --workers 2 --threads 4 \
    >> $LOG/rerun_$1.log 2>&1
}
case $1 in
  a) run a ;;
  b) until grep -q "^done" $LOG/rerun_pilot.log; do sleep 60; done; run b ;;
esac
