#!/bin/bash
# Step 1 of sweep_facula_B_keepbis.dag (one job per line of parameters_facula_B_keepbis.txt): the configuration of
# sweep_facula_B.dag with remove_bis_spot = 0, and its grids (nothing is computed if they are there):
#   bash build_grids_facula_B_keepbis.sh <threads> <Temp> <B_fc>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_facula_B_keepbis.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

Temp=$(printf "%.0f" "$2")
cname=$(conf_name_keepbis "$Temp" "$3")
conf="${CONFS}/sunsim_${cname}.conf"
write_conf_keepbis "$Temp" "$3" "$conf" || exit 1
python -m sunsim.sdo --build-grids --conf "$conf" --grids-cache "${GRIDS}/grids_${cname}.pkl"
