#!/bin/bash
# Step 3 of spot_models.dag (one job, after all the simulations): table of the MAD / RMS of every set,
# ${BASE_SM}/results_${TAG}/sweep_stats.csv (the figures: spot_models.ipynb)
#   bash collect_spot_models.sh
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_spot_models.sh"

out="${BASE_SM}/results_${TAG}"
mkdir -p "$out"
python -c "
import sys
from sunsim.observations import load_sweep_stats
df = load_sweep_stats(sys.argv[1])
df.to_csv(sys.argv[2], index=False)
print('%d sets -> %s' % (len(df), sys.argv[2]))
" "$SETS" "${out}/sweep_stats.csv"
