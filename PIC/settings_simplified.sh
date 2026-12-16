#!/bin/bash
# Settings of simplified_regions.dag: the decade at 4096 px (60 rings, hmi.M_45s) with the chosen set of
# parameters_simplified.txt (one line: noise_th, B_th, I_th, A_th, B_fc, Temp, remove_bis_spot; the configuration of
# sweep_facula_B.dag, remove_bis_spot = 0 as sweep_facula_B_keepbis.dag), and the regions simplified
# (simplified_regions.py): every spot / plage region replaced by a circle of the same projected area at its centre of
# gravity, then at most N spots / faculae per day (closest regions merged), the scenarios of scenarios_simplified.txt.
# Everything in ${BASE_SR}. Sourced by identify_simplified.sh, aggregate_simplified.sh, build_grids_simplified.sh,
# run_simplified.sh and collect_simplified.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_facula_B.sh"       # MAGNETOGRAM=45s, SIZE=4096, N_RINGS=60, write_conf_facula_B

N_BLOCKS=80                            # identification: the days in N_BLOCKS jobs (= Queue of identify_simplified.sub)
TAG=simplified_m${MAGNETOGRAM}_size_${SIZE}_N${N_RINGS}
BASE_SR=${BASE}/simplified_regions     # ident/, confs/, grids/, sets_<TAG>/, results_<TAG>/
IDENT=${BASE_SR}/ident                 # days/<date>.npz + .json, examples/<date>.npz, <scenario>/ (filling factors)
CONFS=${BASE_SR}/confs
GRIDS=${BASE_SR}/grids
SETS=${BASE_SR}/sets_${TAG}            # <scenario>/ : simulation and stats.json of every scenario
PARAMS=${PIPELINES}/parameters_simplified.txt
SCENARIOS=${PIPELINES}/scenarios_simplified.txt
EXAMPLES="2015-09-02 2017-09-06 2020-06-15 2023-08-01"   # days whose maps are written (ident/examples/)

# the chosen set (first line of PARAMS): noise_th B_th I_th A_th B_fc Temp remove_bis_spot
read -r noise_th B_th I_th A_th B_fc Temp remove_bis_spot < <(grep -v '^#' "$PARAMS" | head -1)
Temp=$(printf "%.0f" "$Temp")

# 1 if B_fc and remove_bis_spot of PARAMS are numbers (the simulations need them, not the identification)
chosen_set_complete() {
    [[ "$B_fc" =~ ^[0-9.]+$ ]] && [[ "$remove_bis_spot" =~ ^[01]$ ]]
}

# configuration and grids of the chosen set: those of sweep_facula_B.dag (remove_bis_spot = 1) or
# sweep_facula_B_keepbis.dag (remove_bis_spot = 0), copied from there if they exist
conf_name_simplified() {
    echo "T_${Temp}_Bfc_$(printf "%g" "$B_fc")_rbs${remove_bis_spot}_N${N_RINGS}"
}
grids_source() {
    if [ "$remove_bis_spot" = 0 ]; then
        echo "${BASE}/facula_B_keepbis/grids/grids_T_${Temp}_Bfc_$(printf "%g" "$B_fc")_keepbis_N${N_RINGS}.pkl"
    else
        echo "${BASE}/facula_B/grids/grids_T_${Temp}_Bfc_$(printf "%g" "$B_fc")_N${N_RINGS}.pkl"
    fi
}

# write_conf_facula_B with remove_bis_spot of the chosen set:  write_conf_simplified <file>
write_conf_simplified() {
    write_conf_facula_B "$Temp" "$B_fc" "$1" || return 1
    awk -v r="$remove_bis_spot" '/^remove_bis_spot *:/ {print "remove_bis_spot: " r; next} {print}' "$1" > "$1.tmp" &&
        mv "$1.tmp" "$1"
    if ! grep -q "^remove_bis_spot: ${remove_bis_spot}$" "$1"; then
        echo "ERROR: no remove_bis_spot line in $1"
        return 1
    fi
}
