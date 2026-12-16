#!/bin/bash
# Step 3 of simplified_regions.dag (one job): the configuration of the chosen set (parameters_simplified.txt) and its
# grids, copied from sweep_facula_B.dag / sweep_facula_B_keepbis.dag if they are there (read only), else computed
# (nothing is computed if the copy has the grids of this configuration):
#   bash build_grids_simplified.sh <threads>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_simplified.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

if ! chosen_set_complete; then
    echo "ERROR: B_fc = '$B_fc', remove_bis_spot = '$remove_bis_spot' in $PARAMS: give the chosen set, then submit the rescue DAG"
    exit 1
fi
cname=$(conf_name_simplified)
conf="${CONFS}/sunsim_${cname}.conf"
grids="${GRIDS}/grids_${cname}.pkl"
write_conf_simplified "$conf" || exit 1
mkdir -p "$GRIDS"
src=$(grids_source)
if [ ! -f "$grids" ] && [ -f "$src" ]; then
    echo "grids copied from $src"
    cp "$src" "$grids"
fi
python -m sunsim.sdo --build-grids --conf "$conf" --grids-cache "$grids"
