#!/bin/bash
# Step 4 of uninformed_decade_v4.dag (one job, after the training): synthetic masks at the days of the SOHO/MDI-Debrecen
# catalogue 1996-2010 (cycles 22 and 23 from SILSO, uninformed_debrecen.py synth):
# ${BASE_V4}/debrecen/synthetic_sdd_700.pkl  (bash uninformed_debrecen_v4.sh <workers>)
# Needs ${SDD_DIR}/sdd_daily.pkl (uninformed_debrecen.py parse, copied from the laptop).
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_uninformed_v4.sh"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "${PIPELINES}/uninformed_debrecen.py" synth --decade "$BASE_V4" --sdd "$SDD_DIR" --workers "$1"
