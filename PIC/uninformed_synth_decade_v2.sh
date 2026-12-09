#!/bin/bash
# Step 3 of uninformed_decade_v2.dag (one job, after the training): N_REAL_DECADE realizations of the whole decade at
# the days of the SDO masks: ${BASE_V2}/synthetic/decade.pkl  (bash uninformed_synth_decade_v2.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_v2.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/uninformed_decade.py" synth-decade --out "$BASE_V2" --maps "$MAPS_V2" --n-real "$N_REAL_DECADE" \
       --workers "$1"
