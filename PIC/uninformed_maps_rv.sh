#!/bin/bash
# Step 1 of uninformed_decade_rv.dag (N_BLOCKS jobs): as uninformed_maps.sh with the thresholds of
# settings_uninformed_rv.sh: ${BASE_R}/maps  (bash uninformed_maps_rv.sh <workers> <block>)
# A block can be started again: the days done are skipped.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_rv.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/uninformed_decade.py" maps-local --data "$SDO_DATA" --out "$BASE_R" --start "$START" \
       --end "$END" --block "$2" --n-blocks "$N_BLOCKS" --workers "$1"
