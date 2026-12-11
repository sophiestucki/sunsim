#!/bin/bash
# Settings of uninformed_decade_v4.dag: as uninformed_decade_v3.dag with the peak areas of the regions against the
# activity of the cycles (--size-activity: logA_mean, logA_sigma at activity 1 and logA_mean_min, logA_sigma_min at 0,
# fitted on the SDO peaks), so that a more active Sun has larger regions (as in SDO and in the SOHO/MDI-Debrecen
# catalogue). Same SDO masks (${BASE_U}/maps, noise_th = 8, I_th = 0.8, A_th = 10); everything new in ${BASE_V4}:
#   model/      model.json, statistics.pkl, bins.csv, features.pkl, train.log
#   synthetic/  <min|max>_<k>/, statistics.pkl, synth.log; decade.pkl, synth_decade.log
#   debrecen/   synthetic_sdd_700.pkl (the days of the Debrecen catalogue 1996-2010, uninformed_debrecen.py)
# Sourced by uninformed_train_v4.sh, uninformed_synth_v4.sh, uninformed_synth_decade_v4.sh, uninformed_debrecen_v4.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed.sh"

BASE_V4=${BASE}/uninformed_decade_v4
MAPS_V4=${BASE_U}/maps                 # the SDO masks of uninformed_decade.dag
export UM_NOISE_TH=8                   # thresholds of uninformed_decade.py (THRESHOLDS) = those of the masks
export UM_I_TH=0.8
export UM_A_TH=10
TRAIN_V4="--cycle-amps --elong-grid 1 1.5 2 2.5 --tilt-grid 0.5 --k-grid 20 40 80 160 --tau-grid 20 30 60"
TRAIN_V4="${TRAIN_V4} --ff-weight 50 --size-activity"
N_REAL_DECADE=3                        # realizations of the whole decade
SDD_DIR=${BASE}/debrecen_SDD               # sdd_daily.pkl of uninformed_debrecen.py parse
