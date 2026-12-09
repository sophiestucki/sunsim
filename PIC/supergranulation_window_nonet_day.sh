#!/bin/bash
# One day of supergranulation_window_nonet.dag: as supergranulation_window_day.sh with --no-network-velocity (the
# network removed from the dopplergrams too); as supergranulation_haywood_day.sh with --window-mode start and the
# thresholds of settings_supergranulation_window_nonet.sh (identifications at the start and the end of the window of every
# exposure; the FITS deleted right after processing):  bash supergranulation_window_nonet_day.sh <threads> <YYYY-MM-DD>
# A day can be started again: what is done is skipped. Exit code 1 if an identification or a frame failed.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_supergranulation_window_nonet.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1
day=$2

python "${PIPELINES}/supergranulation_haywood.py" day --date "$day" --out "$SG_OUT" --harpsn "$HARPSN" \
       --size "$SG_SIZE" --n-rings "$SG_RINGS" $SG_THRESHOLDS --window "$SG_WINDOW" --window-mode start --max-fallback "$SG_MAX_FALLBACK" --no-network-velocity \
       --mu-min "$SG_MU_MIN" --workers "$SG_WORKERS" --tmp "${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}"
