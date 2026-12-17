#!/bin/bash
# Step 1 of spot_models.dag (one job per line of grids_spot_models.txt): the configuration of a (Temp, B_fc, CS) and its
# grids (nothing is computed if they are there):
#   bash build_grids_spot_models.sh <threads> <Temp> <B_fc> <CS>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_spot_models.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

Temp=$(printf "%.0f" "$2")
cname=$(conf_name_spot "$Temp" "$3" "$4")
conf="${CONFS}/sunsim_${cname}.conf"
mkdir -p "$CONFS" "$GRIDS"
write_conf_spot "$Temp" "$3" "$4" "$conf" || exit 1
python -m sunsim.sdo --build-grids --conf "$conf" --grids-cache "${GRIDS}/grids_${cname}.pkl"
