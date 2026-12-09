#!/bin/bash
# supergranulation_window_allq.dag: the collect step of supergranulation_window.dag with every HARPS-N exposure (no
# quality cut): SunSim (maps; maps + dopplergram) at the time of every exposure, in ${SG_OUT}/${SG_RESULTS_ALLQ}
# (exposures.csv, statistics, figures):  bash supergranulation_window_allq_collect.sh <threads>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_supergranulation_window_allq.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

write_conf_sg "$SG_CONF" || exit 1
python "${PIPELINES}/supergranulation_haywood.py" collect --out "$SG_OUT" --start "$SG_START" --conf "$SG_CONF" \
       --mps-folder "$SG_MPS" --mask "$SG_MASK" --interventions "$INTERVENTIONS" --n-rings "$SG_RINGS" \
       --harpsn "$HARPSN" --all-exposures --results "$SG_RESULTS_ALLQ" $SG_OPTIONS_ALLQ
