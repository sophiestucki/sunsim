#!/bin/bash
# Step 1 of training_set.dag (one job per line of grids_training.txt): the configuration (N_RINGS rings, ccf_norm = 2,
# Dumusque bisector times mu of amplitude CS, facula_B = B_fc) and its grids (nothing is computed if they are there):
#   bash build_grids_training.sh <threads> <Temp> <B_fc> <CS>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_training.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

cname=$(conf_name_training "$2" "$3" "$4")
conf="${CONFS}/sunsim_${cname}.conf"
write_conf_training "$(printf "%.0f" "$2")" "$3" "$4" "$conf" || exit 1
python -m sunsim.sdo --build-grids --conf "$conf" --grids-cache "${GRIDS}/grids_${cname}.pkl"
