#!/bin/bash
# Settings of training_set.dag: a training set of CCF time series (neural network) from the SDO forward model of the
# decade (START to END of settings.sh) as sweep_facula_B.dag (4096 px, 60 rings, hmi.M_45s, plage, ccf_norm = 2, the
# Dumusque bisector times mu on the spots, facula_B), over wide ranges of the parameters, also unphysical
# (training_design.py: Latin hypercubes, noise_th fixed at 8 because only max(noise_th, B_th) matters):
#   parameters_training.txt : noise_th, B_th, I_th, A_th, B_fc, Temp, CS (one simulation per line; CS =
#                             convective_shift, amplitude of the Dumusque bisector; no comment: the submit files queue
#                             from it)
#   grids_training.txt      : Temp, B_fc, CS (one configuration and grid per line)
# Everything in ${BASE_TR}:
#   confs/, grids/          the configurations and grids of every (Temp, B_fc, CS)
#   sets/ident/<set label>/ the identification of every set of thresholds (filling_factors_N60.npz, summary.csv)
#   sets/<name>/            the simulation of every line (rv, lc, fwhm, bis, contrast, ff, ccf, ccf_rv .txt)
#   training_set.npz        all the lines together (collect_training.py)
# Sourced by build_grids_training.sh, identify_training.sh, aggregate_training.sh, run_training.sh and
# collect_training.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings.sh"

MAGNETOGRAM=45s                        # hmi.M_45s
SIZE=4096                              # pixels of the HMI images (full resolution)
N_RINGS=60                             # rings of the SunSim grid (write_conf uses it)
N_BLOCKS=80                            # identification: the days in N_BLOCKS jobs (= Queue of identify_training.sub)
CCF_NORM=2                             # raw ring CCFs
DUMUSQUE_MU_SCALING="0, 1"             # a, b: the bisector of a ring times a + b mu
FACULAE=plage
BASE_TR=${BASE}/training_set
CONFS=${BASE_TR}/confs
GRIDS=${BASE_TR}/grids
SETS=${BASE_TR}/sets                   # <name>/ : the simulation of every line of the parameter file
IDENT=${SETS}/ident                    # <set label>/ : the identification of every set of thresholds
PARAMS=${PIPELINES}/parameters_training.txt
PARAM_COLUMNS=noise_th,B_th,I_th,A_th,B_fc,Temp,CS  # the columns of PARAMS (identify_days.py --columns)

# name of the configuration and of the grids of a (Temp, B_fc, CS):  conf_name_training <Temp> <B_fc> <CS>
conf_name_training() {
    echo "T_$(printf "%.0f" "$1")_Bfc_$(printf "%.0f" "$2")_cs_$(printf "%.2f" "$3")_N${N_RINGS}"
}

# name of the folder of a line:  line_name_training <noise_th> <B_th> <I_th> <A_th> <B_fc> <Temp> <CS>
# (the same as name() of collect_training.py)
line_name_training() {
    printf "noise_th_%.1f_B_th_%.1f_I_th_%.3f_A_th_%.1f_B_fc_%.0f_T_%.0f_cs_%.2f" "$@"
}

# write_conf of settings.sh with ccf_norm = CCF_NORM, the Dumusque bisector times mu of amplitude CS and facula_B:
#   write_conf_training <Temp> <B_fc> <CS> <file>
write_conf_training() {
    write_conf "$1" "$4"
    awk -v cs="$3" -v mu="$DUMUSQUE_MU_SCALING" -v n="$CCF_NORM" -v B="$2" '
        /^ccf_norm *:/       {print "ccf_norm : " n; next}
        /^convective_shift:/ {print "convective_shift: " cs; print "dumusque_mu_scaling: " mu; print "facula_B: " B; next}
        {print}' "$4" > "$4.tmp" && mv "$4.tmp" "$4"
    if ! grep -q "^convective_shift: $3$" "$4" || ! grep -q "^ccf_norm : ${CCF_NORM}$" "$4" ||
       ! grep -q "^facula_B: $2$" "$4"; then
        echo "ERROR: no convective_shift or ccf_norm line in $4"
        return 1
    fi
}
