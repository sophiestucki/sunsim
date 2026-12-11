#!/bin/bash
# Settings of pspt_cak.dag (sourced by pspt_cak_day.sh and pspt_cak_collect.sh), on top of settings.sh (environment):
# the PSPT Ca II K images (https://lasp.colorado.edu/pspt/data/, 1998-2015) of the SDO period, each with the HMI
# identification of the closest 720 s continuum (QUALITY 0) and its 45 s magnetogram, both on a common grid of the disc
# (PSPT_SIZE x PSPT_SIZE pixels, ~ the PSPT pixels; HMI resampled to it before the identification), and the mean
# Ca II K intensity of the quiet Sun, the network, the plage (faculae) and the spots at every position (pspt_cak.py).
#   - the PSPT images are kept in ${PSPT_DATA} (YYYY/MM/DD/K/), the HMI files deleted after every image;
#   - PSPT turned by P0 (north up), its centre registered on HMI (shift <= PSPT_MAX_SHIFT px, largest correlation of
#     the Ca II K contrast with |B| / mu); images with a correlation < PSPT_MIN_CORR left out of the averages.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings.sh"                       # BASE, environment

PSPT_DATA=/data/spotless/scratch/sstucki/PSPT          # PSPT images (kept)
PSPT_START=2010-05-01                                  # first HMI images; the PSPT archive ends 2015-06-08
PSPT_END=2015-07-01                                    # (END excluded): one job per day of pspt_cak_days.txt
PSPT_SIZE=1800                                         # pixels of the common grid (disc diameter; PSPT radius ~915-945 px)
PSPT_PER_DAY=1                                         # PSPT images per day (the middle one of the day; 0: all, ~6)
PSPT_MAX_DT=900                                        # [s] largest |t_PSPT - t_HMI continuum|
PSPT_MAX_SHIFT=6                                       # [PSPT px] largest shift of the header centre (registration)
PSPT_MIN_CORR=0.3                                      # images with a smaller PSPT - HMI correlation not averaged
PSPT_THRESHOLDS="--noise-th 8 --B-th 24 --I-th 0.87 --A-th 20 --mu-area 0.1"   # faculae = plage (as SunSim)
PSPT_OUT=${BASE}/pspt_cak_${PSPT_START}_${PSPT_END}_I0.87_A20_N${PSPT_SIZE}      # days/<date>/, results/
