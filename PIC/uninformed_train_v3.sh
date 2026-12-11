#!/bin/bash
# Step 1 of uninformed_decade_v3.dag (one job): training on the masks of ${MAPS_V3} with the options TRAIN_V3 of
# settings_uninformed_v3.sh: ${BASE_V3}/model/model.json  (bash uninformed_train_v3.sh <workers>)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_v3.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

# shellcheck disable=SC2086
python "${PIPELINES}/uninformed_decade.py" train --out "$BASE_V3" --maps "$MAPS_V3" --start "$START" --workers "$1" \
       $TRAIN_V3
