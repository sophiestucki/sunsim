#!/usr/bin/env python
"""
Design of training_set.dag: parameter sets of the SDO forward model of the decade spread over wide ranges (also
unphysical values), to make a training set of CCF time series for a neural network.

  python training_design.py [--n-ident 100] [--n-grids 40] [--per-ident 10] [--seed 1]

  identification sets : Latin hypercube in B_th, I_th, log10(A_th) (RANGES); noise_th fixed at NOISE_TH (a pixel is
                        active if |B| >= noise_th and |B| > B_th: only max(noise_th, B_th) matters, so B_th starts at
                        noise_th and noise_th is not varied)
  grids               : Latin hypercube in Temp (T_quiet - T_spot), B_fc (mean field of the faculae) and CS
                        (convective_shift, amplitude of the Dumusque bisector of the spots): one SunSim configuration
                        and grid each
  lines               : every identification set with per-ident different grids, the grids used equally often

Writes parameters_training.txt (noise_th, B_th, I_th, A_th, B_fc, Temp, CS: one simulation per line) and
grids_training.txt (Temp, B_fc, CS: one grid per line) next to this script.
"""
import argparse
import os

import numpy as np
from scipy.stats import qmc

NOISE_TH = 8.0
RANGES = dict(B_th=(8.0, 100.0),            # G
              I_th=(0.50, 1.00),            # fraction of the mean quiet intensity
              log10_A_th=(0.0, np.log10(500.0)),   # A_th from 1 to 500 uHem, uniform in log
              Temp=(100.0, 2500.0),         # K
              B_fc=(0.0, 600.0),            # G (MURaM faculae: 200 G; 0: faculae = quiet Sun)
              CS=(0.0, 3.0))                # Dumusque bisector amplitude (1: as in sweep_facula_B.dag)


def lhs(names, n, rng):
    x = qmc.LatinHypercube(d=len(names), seed=rng).random(n)
    lo = np.array([RANGES[k][0] for k in names])
    hi = np.array([RANGES[k][1] for k in names])
    return lo + x * (hi - lo)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--n-ident', type=int, default=100)
    p.add_argument('--n-grids', type=int, default=40)
    p.add_argument('--per-ident', type=int, default=10)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args(argv)
    rng = np.random.default_rng(a.seed)

    x = lhs(['B_th', 'I_th', 'log10_A_th'], a.n_ident, rng)
    ident = np.column_stack([np.round(x[:, 0], 1), np.round(x[:, 1], 3), np.round(10**x[:, 2], 1)])
    g = lhs(['Temp', 'B_fc', 'CS'], a.n_grids, rng)
    grids = np.column_stack([np.round(g[:, 0]), np.round(g[:, 1]), np.round(g[:, 2], 2)])

    # every identification set with per-ident distinct grids, always among the least used ones
    used = np.zeros(a.n_grids, dtype=int)
    lines = []
    for i in rng.permutation(a.n_ident):
        order = np.lexsort((rng.random(a.n_grids), used))
        for j in order[:a.per_ident]:
            used[j] += 1
            lines.append((NOISE_TH, *ident[i], grids[j, 1], grids[j, 0], grids[j, 2]))
    lines.sort()

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'parameters_training.txt'), 'w') as f:
        for n, B, I, A, Bfc, T, cs in lines:
            f.write('%g %.1f %.3f %.1f %.0f %.0f %.2f\n' % (n, B, I, A, Bfc, T, cs))
    with open(os.path.join(here, 'grids_training.txt'), 'w') as f:
        for T, Bfc, cs in sorted(map(tuple, grids)):
            f.write('%.0f %.0f %.2f\n' % (T, Bfc, cs))
    print('%d simulations: %d identification sets x %d grids (each grid used %d to %d times)'
          % (len(lines), a.n_ident, a.per_ident, used.min(), used.max()))


if __name__ == '__main__':
    main()
