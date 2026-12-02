#!/bin/bash
# Step 5 of training_set.dag (one job, after all the simulations): all the lines of parameters_training.txt in
# ${BASE_TR}/training_set.npz (collect_training.py; the lines not simulated are listed and left out)
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_training.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/collect_training.py" --params "$PARAMS" --sets "$SETS" --out "${BASE_TR}/training_set.npz"
