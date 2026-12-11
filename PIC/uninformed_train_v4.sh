#!/bin/bash
# Step 1 of uninformed_decade_v4.dag (one job): training on the masks of ${MAPS_V4} with the options TRAIN_V4 of
# settings_uninformed_v4.sh: ${BASE_V4}/model/model.json  (bash uninformed_train_v4.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_v4.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

# shellcheck disable=SC2086
python "${PIPELINES}/uninformed_decade.py" train --out "$BASE_V4" --maps "$MAPS_V4" --start "$START" --workers "$1" \
       $TRAIN_V4
