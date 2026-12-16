#!/bin/bash
# Step 1 of simplified_regions.dag (N_BLOCKS jobs): identification of one block of days at 4096 px (45 s magnetograms)
# with the thresholds of parameters_simplified.txt, and the cell filling factors of every scenario of
# scenarios_simplified.txt (simplified_regions.py identify): ${IDENT}/days/<date>.npz, .json, examples/<date>.npz
#   bash identify_simplified.sh <workers> <block>
# A block can be started again: the days done are skipped.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_simplified.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/simplified_regions.py" identify --data "$SDO_DATA" --out "$IDENT" --start "$START" --end "$END" \
       --size "$SIZE" --n-rings "$N_RINGS" --scenarios "$SCENARIOS" --noise-th "$noise_th" --B-th "$B_th" \
       --I-th "$I_th" --A-th "$A_th" --magnetogram "$MAGNETOGRAM" --examples $EXAMPLES \
       --block "$2" --n-blocks "$N_BLOCKS" --workers "$1"
