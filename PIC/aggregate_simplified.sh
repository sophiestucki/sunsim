#!/bin/bash
# Step 2 of simplified_regions.dag (one job, after all the blocks): the days still missing (one block over the whole
# period: only the days not done), then filling_factors_N<N_RINGS>.npz, summary.csv, parameters.txt of every scenario
# in ${IDENT}/<scenario>:
#   bash aggregate_simplified.sh <workers>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_simplified.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/simplified_regions.py" identify --data "$SDO_DATA" --out "$IDENT" --start "$START" --end "$END" \
       --size "$SIZE" --n-rings "$N_RINGS" --scenarios "$SCENARIOS" --noise-th "$noise_th" --B-th "$B_th" \
       --I-th "$I_th" --A-th "$A_th" --magnetogram "$MAGNETOGRAM" --examples $EXAMPLES \
       --block 0 --n-blocks 1 --workers "$1"
python "${PIPELINES}/simplified_regions.py" aggregate --out "$IDENT" --start "$START" --end "$END" \
       --n-rings "$N_RINGS" --scenarios "$SCENARIOS"
