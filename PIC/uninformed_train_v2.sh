#!/bin/bash
# Step 1 of uninformed_decade_v2.dag (one job): training on the masks of ${MAPS_V2} with the options TRAIN_V2 of
# settings_uninformed_v2.sh: ${BASE_V2}/model/model.json  (bash uninformed_train_v2.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_v2.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

# shellcheck disable=SC2086
python "${PIPELINES}/uninformed_decade.py" train --out "$BASE_V2" --maps "$MAPS_V2" --start "$START" --workers "$1" \
       $TRAIN_V2
