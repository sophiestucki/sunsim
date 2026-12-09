#!/bin/bash
# Settings of supergranulation_window.dag: supergranulation_haywood.dag (2021-05-01 to 2021-08-01, 4096 px, 30 rings,
# dopplergrams corrected as in Haywood et al. 2016) with the best RV parameter set and windows that start at an
# identification:
#   - the p modes averaged over the window of 720 s from the 720 s continuum epoch at or before the middle of every
#     exposure to the epoch 720 s later (supergranulation_haywood.py day --window-mode start);
#   - the identification at the start of the window: the active regions of the simulation of the exposure;
#   - the 45 s dopplergrams of the window projected with the pixels quiet in both the start and the end identification
#     (a pixel that is spot or facula in one of the two maps is removed; the network stays quiet, as in SunSim);
#   - thresholds noise_th 8, B_th 24 G, I_th 0.87, A_th 20 uHem (plage); simulation as sweep_facula_B.dag
#     (ccf_norm = 2, Dumusque bisector times mu on the spots) with T_sp = 487 K and B_fc = 250 G.
#   - missing data (no record, download or identification failed): the closest identification before or after, and the
#     closest 45 s dopplergrams outside the window, within SG_MAX_FALLBACK (only the exposures without any are left out).
# The results of supergranulation_haywood.dag are left as they are; everything in ${SG_OUT}.
# Sourced by supergranulation_window_day.sh and supergranulation_window_collect.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_supergranulation_haywood.sh"     # period, size, rings, window, mu_min, quality, variants

SG_OUT=${BASE}/supergranulation_window_${SG_START}_${SG_END}_I0.87_A20_T487_Bfc250
SG_THRESHOLDS="--noise-th 8 --B-th 24 --I-th 0.87 --A-th 20 --mu-area 0.1 --faculae plage"
SG_MAX_FALLBACK=3600                   # [s] missing identification / 45 s dopplergrams: the closest ones before or after
SG_TEMP=487                            # K, T_quiet - T_spot
SG_FACULA_B=250                        # G, mean field of the faculae (facula_B)
CONVECTIVE_SHIFT=1.0                   # amplitude of the Dumusque bisector
DUMUSQUE_MU_SCALING="0, 1"             # a, b: the bisector of a ring times a + b mu
CCF_NORM=2                             # raw ring CCFs
SG_CONF=${SG_OUT}/sunsim_T_${SG_TEMP}_Bfc_${SG_FACULA_B}.conf  # written by supergranulation_window_collect.sh

# write_conf of settings.sh with ccf_norm = CCF_NORM, the Dumusque bisector times mu and facula_B:  write_conf_sg <file>
write_conf_sg() {
    write_conf "$SG_TEMP" "$1"
    awk -v cs="$CONVECTIVE_SHIFT" -v mu="$DUMUSQUE_MU_SCALING" -v n="$CCF_NORM" -v B="$SG_FACULA_B" '
        /^ccf_norm *:/       {print "ccf_norm : " n; next}
        /^convective_shift:/ {print "convective_shift: " cs; print "dumusque_mu_scaling: " mu; print "facula_B: " B; next}
        {print}' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
    if ! grep -q "^dumusque_mu_scaling" "$1" || ! grep -q "^ccf_norm : ${CCF_NORM}$" "$1" ||
       ! grep -q "^facula_B: ${SG_FACULA_B}$" "$1"; then
        echo "ERROR: no convective_shift or ccf_norm line in $1"
        return 1
    fi
}
