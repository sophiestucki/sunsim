#!/bin/bash
# Step 3 of training_set.dag (one job, after all the blocks): the days still missing and filling_factors_N<N_RINGS>.npz,
# summary.csv, parameters.txt of every set of thresholds (noise_th, B_th, I_th, A_th) of parameters_training.txt, each
# in its own folder ${IDENT}/<set label>; then the daily cells_N<N_RINGS>/ of the set are deleted (~0.2 GB per set, all
# in the .npz): a set with its .npz and without cells_N<N_RINGS>/ is not done again.
#   bash aggregate_training.sh <workers>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_training.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

sets=$(awk -F'[ ,\t]+' 'NF >= 7 && $1 !~ /^#/ {print $1 + 0, $2 + 0, $3 + 0, $4 + 0}' "$PARAMS" | sort -u)
status=0
while read -r noise B I A; do
    label=$(python -c "from sunsim.sdo import set_label; print(set_label(dict(noise_th=$noise, B_th=$B, I_th=$I, A_th=$A, faculae='$FACULAE')))")
    folder="${IDENT}/${label}"
    ff="${folder}/filling_factors_N${N_RINGS}.npz"
    if [ -f "$ff" ] && [ ! -d "${folder}/cells_N${N_RINGS}" ]; then
        echo "noise_th = $noise, B_th = $B, I_th = $I, A_th = $A: already aggregated (${folder})"
        continue
    fi
    echo "noise_th = $noise, B_th = $B, I_th = $I, A_th = $A -> ${folder}"
    if python -m sunsim.sdo --data "$SDO_DATA" --out "$folder" --start "$START" --end "$END" --size "$SIZE" \
              --noise-th "$noise" --B-th "$B" --I-th "$I" --A-th "$A" --faculae "$FACULAE" \
              --magnetogram "$MAGNETOGRAM" --format none --n-rings "$N_RINGS" --workers "$1" && [ -f "$ff" ]; then
        rm -rf "${folder}/cells_N${N_RINGS}"
    else
        status=1
    fi
done <<< "$sets"
exit $status
