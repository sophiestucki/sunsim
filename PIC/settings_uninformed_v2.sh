#!/bin/bash
# Settings of uninformed_decade_v2.dag: uninformed_decade.dag trained again on the same SDO masks (${BASE_U}/maps,
# noise_th = 8, I_th = 0.8, A_th = 10) with one amplitude per cycle (cycle_amp), elongated plage (fac_elong =
# texture_elong calibrated on the shapes of the plage patches >= 300 MSH, Joy tilt fac_tilt = 0.5, fac_shear = 1) and
# wider faculae grids, then the synthetic masks of 3 months at the minimum and maximum and the whole decade. The
# results of uninformed_decade.dag are left as they are; everything new in ${BASE_V2}:
#   model/      model.json, statistics.pkl, bins.csv, features.pkl, train.log
#   synthetic/  <min|max>_<k>/, statistics.pkl, synth.log; decade.pkl (ff, counts and patch shapes of every day of the
#               decade, SDO and n realizations), synth_decade.log
# Sourced by uninformed_train_v2.sh, uninformed_synth_v2.sh and uninformed_synth_decade_v2.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed.sh"

BASE_V2=${BASE}/uninformed_decade_v2
MAPS_V2=${BASE_U}/maps                 # the SDO masks of uninformed_decade.dag
export UM_NOISE_TH=8                   # thresholds of uninformed_decade.py (THRESHOLDS) = those of the masks
export UM_I_TH=0.8
export UM_A_TH=10
TRAIN_V2="--cycle-amps --elong-grid 1 1.5 2 2.5 --tilt-grid 0.5 --k-grid 20 40 80 --tau-grid 20 30 60"
N_REAL_DECADE=3                        # realizations of the whole decade
