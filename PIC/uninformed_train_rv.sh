#!/bin/bash
# Step 2 of uninformed_decade_rv.dag (one job, after all the maps): as uninformed_train.sh on the masks of
# ${BASE_R}/maps: ${BASE_R}/model/model.json  (bash uninformed_train_rv.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_rv.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/uninformed_decade.py" train --out "$BASE_R" --start "$START" --workers "$1"
