#!/usr/bin/env python
"""
Step 5 of training_set.dag: the simulations of all the lines of parameters_training.txt in one file.

  python collect_training.py --params parameters_training.txt --sets SETS --out training_set.npz

training_set.npz:
  columns   names of the parameters (noise_th, B_th, I_th, A_th, B_fc, Temp, CS)
  params    (n_lines, 7) their values, one row per simulated line
  names     (n_lines,) the folders of the lines in SETS
  time      (n_epochs,) days since START (the union of the epochs of all the lines), dates (n_epochs,)
  ccf_rv    (n_v,) velocities of the CCFs [km/s]
  ccf       (n_lines, n_epochs, n_v) float32, the CCF of every epoch (NaN where a line has no such epoch)
  rv, fwhm, bis, contrast, lc, ff_sp, ff_fc   (n_lines, n_epochs) float32
  missing   the folders of the lines not simulated (left out)
"""
import argparse
import os
import re

import numpy as np

COLUMNS = ['noise_th', 'B_th', 'I_th', 'A_th', 'B_fc', 'Temp', 'CS']
SERIES = ['rv', 'fwhm', 'bis', 'contrast', 'lc']


def name(p):
    """The folder of a line (line_name_training of settings_training.sh)."""
    return 'noise_th_%.1f_B_th_%.1f_I_th_%.3f_A_th_%.1f_B_fc_%.0f_T_%.0f_cs_%.2f' % tuple(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--params', required=True)
    ap.add_argument('--sets', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)

    lines = [[float(x) for x in re.split(r'[ ,\t]+', l.strip())] for l in open(a.params)
             if l.strip() and not l.startswith('#')]
    done, missing = [], []
    for p in lines:
        folder = os.path.join(a.sets, name(p))
        ok = all(os.path.exists(os.path.join(folder, f + '.txt')) for f in SERIES + ['ff', 'ccf', 'ccf_rv'])
        (done if ok else missing).append((p, folder))
    print('%d lines simulated, %d missing' % (len(done), len(missing)), flush=True)
    for _, folder in missing:
        print('missing: %s' % folder)
    if not done:
        raise SystemExit('nothing to collect')

    times = [np.loadtxt(os.path.join(f, 'rv.txt'), ndmin=2)[:, 0] for _, f in done]
    time = np.unique(np.concatenate(times))
    ccf_rv = np.loadtxt(os.path.join(done[0][1], 'ccf_rv.txt'))
    n, T, V = len(done), len(time), len(ccf_rv)
    out = {k: np.full((n, T), np.nan, dtype=np.float32) for k in SERIES + ['ff_sp', 'ff_fc']}
    out['ccf'] = np.full((n, T, V), np.nan, dtype=np.float32)
    for i, ((p, folder), t) in enumerate(zip(done, times)):
        idx = np.searchsorted(time, t)
        for k in SERIES:
            out[k][i, idx] = np.loadtxt(os.path.join(folder, k + '.txt'), ndmin=2)[:, 1]
        ff = np.loadtxt(os.path.join(folder, 'ff.txt'), ndmin=2)
        out['ff_sp'][i, idx], out['ff_fc'][i, idx] = ff[:, 1], ff[:, 2]
        if not np.allclose(np.loadtxt(os.path.join(folder, 'ccf_rv.txt')), ccf_rv):
            raise SystemExit('%s: other CCF velocities than %s' % (folder, done[0][1]))
        out['ccf'][i, idx] = np.loadtxt(os.path.join(folder, 'ccf.txt'), ndmin=2)
        if (i + 1) % 50 == 0:
            print('%d / %d' % (i + 1, n), flush=True)

    # the dates of the epochs, from the summary.csv of the identifications
    dates = {}
    for _, folder in done:
        rows = np.genfromtxt(os.path.join(folder, 'summary.csv'), delimiter=',', names=True, dtype=None,
                             encoding=None)
        dates.update({float(r['t']): str(r['date']) for r in np.atleast_1d(rows)})
    np.savez(a.out, columns=np.array(COLUMNS), params=np.array([p for p, _ in done]),
             names=np.array([os.path.basename(f) for _, f in done]), time=time,
             dates=np.array([dates.get(float(t), '') for t in time]), ccf_rv=ccf_rv,
             missing=np.array([os.path.basename(f) for _, f in missing]), **out)
    print('written: %s (%d lines, %d epochs, %d velocities)' % (a.out, n, T, V))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
