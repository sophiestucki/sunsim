#!/bin/bash
# Step 4 of training_set.dag (one job per line of parameters_training.txt): simulation of the decade from the
# identification of its thresholds with the grids of its (Temp, B_fc, CS) (build_grids_training.sh): light curve,
# RV, FWHM, BIS, contrast and CCF time series in ${SETS}/<name>/ (no statistics against the observations):
#   bash run_training.sh <threads> <noise_th> <B_th> <I_th> <A_th> <B_fc> <Temp> <CS>
# The folder of the line links the filling factors of its set. A line already simulated is not done again.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_training.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

noise_th=$2
B_th=$3
I_th=$4
A_th=$5
B_fc=$6
Temp=$7
CS=$8

folder="${SETS}/$(line_name_training "$noise_th" "$B_th" "$I_th" "$A_th" "$B_fc" "$Temp" "$CS")"
cname=$(conf_name_training "$Temp" "$B_fc" "$CS")
conf="${CONFS}/sunsim_${cname}.conf"
grids="${GRIDS}/grids_${cname}.pkl"
label=$(python -c "from sunsim.sdo import set_label; print(set_label(dict(noise_th=$noise_th, B_th=$B_th, I_th=$I_th, A_th=$A_th, faculae='$FACULAE')))")
ident="${IDENT}/${label}"

for f in "$conf" "$grids" "${ident}/filling_factors_N${N_RINGS}.npz"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f is missing: run build_grids_training.sh, identify_training.sh and aggregate_training.sh first"
        exit 1
    fi
done
mkdir -p "$folder"
for f in "filling_factors_N${N_RINGS}.npz" summary.csv parameters.txt; do
    ln -sfn "${ident}/${f}" "${folder}/${f}"
done

python -m sunsim.sdo --simulate-only --out "$folder" --conf "$conf" --grids-cache "$grids" --chunk-size 500 || exit 1
echo "Done: ${folder}"
