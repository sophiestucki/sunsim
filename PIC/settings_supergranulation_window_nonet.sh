#!/bin/bash
# Settings of supergranulation_window_nonet.dag: test of supergranulation_window.dag with the network removed too
# (supergranulation_haywood.py day --no-network-velocity: the dopplergrams projected with the pixels that are not
# active at all, neither spot nor plage nor network, in both the start and the end identification of the window), on
# the 10 days of supergranulation_window_nonet_days.txt (spread over 2021-05-01 to 2021-08-01, 63 to 96 exposures with
# obs_quality >= 0.99 each). Same thresholds, simulation and variants as supergranulation_window.dag; everything in
# ${SG_OUT}. Sourced by supergranulation_window_nonet_day.sh and supergranulation_window_nonet_collect.sh.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_supergranulation_window.sh"

SG_OUT=${BASE}/supergranulation_window_nonet_test_I0.87_A20_T487_Bfc250
SG_CONF=${SG_OUT}/sunsim_T_${SG_TEMP}_Bfc_${SG_FACULA_B}.conf  # written by supergranulation_window_nonet_collect.sh
