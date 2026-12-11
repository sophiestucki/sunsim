#!/bin/bash
# Step 2 of uninformed_decade_v3.dag (one job, after the training): 3 months of synthetic masks at the minimum and the
# maximum with the model of ${BASE_V3}/model: ${BASE_V3}/synthetic  (bash uninformed_synth_v3.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_v3.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/uninformed_decade.py" synth --out "$BASE_V3" --maps "$MAPS_V3" --min "$SYN_MIN" --max "$SYN_MAX" \
       --workers "$1"
