#!/bin/bash
# Settings of uninformed_decade_rv.dag: uninformed_decade.dag again with the thresholds of the best radial velocity
# (noise_th = 8, I_th = 0.87, A_th = 20) instead of noise_th = 8, I_th = 0.8, A_th = 10: the SDO masks at 1024 px from
# the hmi.M_45s magnetograms, the training of the generator and 3 months of synthetic masks at the solar minimum and
# maximum. The results of uninformed_decade.dag are left as they are; everything new in ${BASE_R}:
#   maps/       the SDO masks (spot_map_<t>.npz, faculae_map_<t>.npz, days/<date>.json, summary.csv)
#   model/      model.json (the parameters of the generator), statistics.pkl, bins.csv, features.pkl, train.log
#   synthetic/  <min|max>_<k>/ (the synthetic masks), statistics.pkl, synth.log
# Sourced by uninformed_maps_rv.sh, uninformed_train_rv.sh and uninformed_synth_rv.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed.sh"

BASE_R=${BASE}/uninformed_decade_rv
export UM_NOISE_TH=8                   # thresholds of uninformed_decade.py (THRESHOLDS)
export UM_I_TH=0.87
export UM_A_TH=20
