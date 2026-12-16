#!/bin/bash
# Step 5 of simplified_regions.dag (one job, after all the simulations): table of the MAD / RMS of every scenario,
# ${BASE_SR}/results_${TAG}/sweep_stats.csv (the figures: simplified_regions.ipynb)
#   bash collect_simplified.sh
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_simplified.sh"

out="${BASE_SR}/results_${TAG}"
mkdir -p "$out"
python -c "
import sys
from sunsim.observations import load_sweep_stats
df = load_sweep_stats(sys.argv[1])
df.to_csv(sys.argv[2], index=False)
print('%d scenarios -> %s' % (len(df), sys.argv[2]))
" "$SETS" "${out}/sweep_stats.csv"
