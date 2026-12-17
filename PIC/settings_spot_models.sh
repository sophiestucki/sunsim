#!/bin/bash
# Settings of spot_models.dag: sweep_facula_B_keepbis.dag (the decade at 4096 px, 60 rings, hmi.M_45s, ccf_norm = 2,
# spot bisector kept: remove_bis_spot = 0, Dumusque bisector times mu added to the spots) for several spot models:
# T_sp (Temp) and the amplitude CS of the Dumusque bisector (convective_shift).
#   parameters_spot_models.txt : noise_th, B_th, I_th, A_th, B_fc, Temp, CS (one simulation per line)
#   grids_spot_models.txt      : Temp, B_fc, CS (one configuration and its grids per line)
# The identification of sweep_facula_B.dag is reused (read only: the filling factors depend only on the thresholds);
# configurations, grids and simulations in ${BASE_SM}. Sourced by build_grids_spot_models.sh, run_spot_models.sh and
# collect_spot_models.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_facula_B.sh"

IDENT_FB=${IDENT}                      # <set label>/ : identification of sweep_facula_B.dag
TAG=spot_models_m${MAGNETOGRAM}_size_${SIZE}_N${N_RINGS}
BASE_SM=${BASE}/spot_models            # confs/, grids/, sets_<TAG>/, opt_rv_<TAG>/, results_<TAG>/
CONFS=${BASE_SM}/confs
GRIDS=${BASE_SM}/grids
SETS=${BASE_SM}/sets_${TAG}            # <name>/ : simulation and stats.json of every line of the parameter file
IDENT=${IDENT_FB}
PARAMS=${PIPELINES}/parameters_spot_models.txt

# names of the configuration and of the grids of a (Temp, B_fc, CS):  conf_name_spot <Temp> <B_fc> <CS>
conf_name_spot() {
    echo "T_$(printf "%.0f" "$1")_Bfc_$(printf "%g" "$2")_CS_$(printf "%.2f" "$3")_keepbis_N${N_RINGS}"
}

# write_conf_facula_B with convective_shift = CS and remove_bis_spot = 0:  write_conf_spot <Temp> <B_fc> <CS> <file>
write_conf_spot() {
    local cs_default=${CONVECTIVE_SHIFT}
    CONVECTIVE_SHIFT=$3
    write_conf_facula_B "$1" "$2" "$4"
    local status=$?
    CONVECTIVE_SHIFT=${cs_default}
    [ $status -eq 0 ] || return 1
    awk '/^remove_bis_spot *:/ {print "remove_bis_spot: 0"; next} {print}' "$4" > "$4.tmp" && mv "$4.tmp" "$4"
    if ! grep -q "^remove_bis_spot: 0$" "$4" || ! grep -q "^convective_shift: $3$" "$4"; then
        echo "ERROR: no remove_bis_spot or convective_shift line in $4"
        return 1
    fi
}
