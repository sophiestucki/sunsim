#!/bin/bash
# Step 3 of uninformed_decade_rv.dag (one job, after the training): as uninformed_synth.sh with the model of
# ${BASE_R}/model: ${BASE_R}/synthetic  (bash uninformed_synth_rv.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_rv.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/uninformed_decade.py" synth --out "$BASE_R" --min "$SYN_MIN" --max "$SYN_MAX" --workers "$1"
