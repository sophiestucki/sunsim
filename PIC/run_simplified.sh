#!/bin/bash
# Step 4 of simplified_regions.dag (one job per line of scenarios_simplified.txt): simulation of the decade from the
# filling factors of one scenario with the grids of the chosen set (build_grids_simplified.sh): light curve, RV,
# FWHM, BIS, contrast and CCF time series, then the MAD and RMS against the observations (stats.json):
#   bash run_simplified.sh <threads> <scenario> <n_sp> <n_fc>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_simplified.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

scenario=$2
folder="${SETS}/${scenario}"
cname=$(conf_name_simplified)
conf="${CONFS}/sunsim_${cname}.conf"
grids="${GRIDS}/grids_${cname}.pkl"
ident="${IDENT}/${scenario}"

for f in "$conf" "$grids" "${ident}/filling_factors_N${N_RINGS}.npz"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f is missing: run identify_simplified.sh, aggregate_simplified.sh and build_grids_simplified.sh first"
        exit 1
    fi
done
mkdir -p "$folder"
for f in "filling_factors_N${N_RINGS}.npz" summary.csv parameters.txt; do
    ln -sfn "${ident}/${f}" "${folder}/${f}"
done

python -m sunsim.sdo --simulate-only --out "$folder" --conf "$conf" --grids-cache "$grids" --chunk-size 500
status=$?
if [ $status -ne 0 ]; then
    echo "Simulation failed (outputs so far kept in $folder)"
    exit $status
fi

# MAD and RMS of this scenario against HARPS-N (RV, FWHM, BIS) and SORCE / TSIS-1 (TSI): ${folder}/stats.json
python -m sunsim.observations stats "$folder" --start "$START" --harpsn "$HARPSN" --interventions "$INTERVENTIONS" \
                                    --sorce "$SORCE" --tsis "$TSIS" $WINDOW \
                                    --param scenario="$scenario" n_sp="$3" n_fc="$4" noise_th="$noise_th" \
                                            B_th="$B_th" I_th="$I_th" A_th="$A_th" B_fc="$B_fc" T_sp="$Temp" \
                                            remove_bis_spot="$remove_bis_spot" || exit 1
echo "Done: ${folder}"
