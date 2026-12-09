#!/bin/bash
# Settings of supergranulation_window_allq.dag: the collect step of supergranulation_window.dag (same days/ in
# ${SG_OUT}, 2021-05-01 to 2021-08-01, best RV set, 720 s windows from the identifications) with every HARPS-N exposure,
# whatever its quality (collect --all-exposures: no data_quality, obs_quality or exposures-per-day cut; obs_quality and
# airmass kept in exposures.csv), for the residuals HARPS-N - SunSim and their velocity power spectral density
# (supergranulation_window_psd.ipynb). One variant: the dopplergrams as results_phys_h2 of supergranulation_window.dag.
# Sourced by supergranulation_window_allq_collect.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_supergranulation_window.sh"

SG_RESULTS_ALLQ=results_all_quality_phys_h2
SG_OPTIONS_ALLQ="--rotation-obs-vr --north-south --clv-deg 5 --clv-drift obs_vr --drift-deg 2 --drift-harmonics 2"
