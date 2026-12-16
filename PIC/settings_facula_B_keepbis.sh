#!/bin/bash
# Settings of sweep_facula_B_keepbis.dag: sweep_facula_B.dag (the decade at 4096 px, 60 rings, hmi.M_45s, ccf_norm = 2,
# Dumusque bisector times mu on the spots) with remove_bis_spot = 0: the spot (MURaM quiet x black-body ratio) keeps
# the bisector of its MURaM CCF, and the Dumusque bisector times mu is added to it (keep_dumusque_mu of
# sweep_components_keepbis.dag). Spot - quiet is then the Dumusque term only, whatever the absolute velocity of MURaM
# (analysis/muram_shift_spot_transit.ipynb). Everything else as sweep_facula_B.dag.
#   parameters_facula_B.txt : noise_th, B_th, I_th, A_th, B_fc, Temp, the same file as sweep_facula_B.dag (all its sets)
# The identification of sweep_facula_B.dag is reused (read only: the filling factors do not depend on the spectra);
# configurations, grids and simulations in ${BASE_KB}. Sourced by build_grids_facula_B_keepbis.sh,
# run_facula_B_keepbis.sh and collect_facula_B_keepbis.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_facula_B.sh"

IDENT_FB=${IDENT}                      # <set label>/ : identification of sweep_facula_B.dag
TAG_FB=${TAG}                          # remove_bis_spot = 1: ${BASE_FB}/sets_${TAG_FB}
TAG=facula_B_keepbis_m${MAGNETOGRAM}_size_${SIZE}_N${N_RINGS}
BASE_KB=${BASE}/facula_B_keepbis       # confs/, grids/, sets_<TAG>/, opt_rv_<TAG>/, results_<TAG>/
CONFS=${BASE_KB}/confs
GRIDS=${BASE_KB}/grids
SETS=${BASE_KB}/sets_${TAG}            # <name>/ : simulation and stats.json of every line of the parameter file
IDENT=${IDENT_FB}
PARAMS=${PIPELINES}/parameters_facula_B.txt         # the sets of sweep_facula_B.dag

# names of the configuration and of the grids of a (Temp, B_fc):  conf_name_keepbis <Temp> <B_fc>
conf_name_keepbis() {
    echo "T_$(printf "%.0f" "$1")_Bfc_$(printf "%g" "$2")_keepbis_N${N_RINGS}"
}

# write_conf_facula_B with remove_bis_spot = 0:  write_conf_keepbis <Temp> <B_fc> <file>
write_conf_keepbis() {
    write_conf_facula_B "$1" "$2" "$3" || return 1
    awk '/^remove_bis_spot *:/ {print "remove_bis_spot: 0"; next} {print}' "$3" > "$3.tmp" && mv "$3.tmp" "$3"
    if ! grep -q "^remove_bis_spot: 0$" "$3"; then
        echo "ERROR: no remove_bis_spot line in $3"
        return 1
    fi
}
