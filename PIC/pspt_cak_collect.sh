#!/bin/bash
# Step 2 of pspt_cak.dag (one job, after all the days): the mean Ca II K intensity (I / I_c) and contrast of every class
# (quiet, network, plage, spot) at every point of the grid over all the images: ${PSPT_OUT}/results/averages.npz,
# images.csv (read by pspt_cak.ipynb).   bash pspt_cak_collect.sh
PIPELINES=/nfs/pic.es/user/s/sstucki/sunsim/PIC
source "${PIPELINES}/settings_pspt_cak.sh"

python "${PIPELINES}/pspt_cak.py" collect --out "$PSPT_OUT" --size "$PSPT_SIZE" --min-corr "$PSPT_MIN_CORR"
