#!/bin/bash
# Step 2 of uninformed_decade_v4.dag (one job, after the training): 3 months of synthetic masks at the minimum and the
# maximum with the model of ${BASE_V4}/model: ${BASE_V4}/synthetic  (bash uninformed_synth_v4.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_v4.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/uninformed_decade.py" synth --out "$BASE_V4" --maps "$MAPS_V4" --min "$SYN_MIN" --max "$SYN_MAX" \
       --workers "$1"
