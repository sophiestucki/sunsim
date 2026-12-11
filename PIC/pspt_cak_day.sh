#!/bin/bash
# One day of pspt_cak.dag: the PSPT Ca II K image(s) of the day downloaded into ${PSPT_DATA} (kept), the HMI
# identification of each (files deleted right after), both on the common grid: ${PSPT_OUT}/days/<date>/
#   bash pspt_cak_day.sh <threads> <YYYY-MM-DD>
# A day can be started again: what is done is skipped. Exit code 1 if an image failed.
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_pspt_cak.sh"
export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1

python "${PIPELINES}/pspt_cak.py" day --date "$2" --pspt "$PSPT_DATA" --out "$PSPT_OUT" --size "$PSPT_SIZE" \
       --per-day "$PSPT_PER_DAY" --max-dt "$PSPT_MAX_DT" --max-shift "$PSPT_MAX_SHIFT" $PSPT_THRESHOLDS \
       --tmp "${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}"
