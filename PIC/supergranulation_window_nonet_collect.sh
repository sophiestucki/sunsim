#!/bin/bash
# Step 2 of supergranulation_window_nonet.dag (one job, after all the days): the configuration of the best RV set
# (T_sp 487 K, B_fc 250 G, ccf_norm 2, Dumusque bisector times mu), then as supergranulation_haywood_collect.sh: the
# frames of every window averaged, the simulation of every exposure (maps; maps + dopplergram), statistics and figures
# in ${SG_OUT}/<results>, once per variant of SG_VARIANTS:  bash supergranulation_window_nonet_collect.sh <threads>
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_supergranulation_window_nonet.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

write_conf_sg "$SG_CONF" || exit 1
status=0
for variant in "${SG_VARIANTS[@]}"; do
    results=${variant%%:*}
    options=${variant#*:}
    echo "==== ${results}: ${options}"
    python "${PIPELINES}/supergranulation_haywood.py" collect --out "$SG_OUT" --start "$SG_START" --conf "$SG_CONF" \
           --mps-folder "$SG_MPS" --mask "$SG_MASK" --interventions "$INTERVENTIONS" --n-rings "$SG_RINGS" \
           $SG_QUALITY --results "$results" $options || status=1
done
exit $status
