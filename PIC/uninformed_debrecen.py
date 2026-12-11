#!/usr/bin/env python
"""
The uninformed-mask model of the decade (uninformed_decade.py) against the SOHO/MDI-Debrecen sunspot catalogue (SDD,
1996-2010, Baranyi et al. 2016, fenyi.solarobs.epss.hun-ren.hu/ftp/pub/SDD/data): the spots of the catalogue are
turned into regions with the extraction of the SDO masks (uninformed_decade.day_features: spots of mu > MU_MIN,
single-linkage clusters of LINK_DEG, regions below A_DET MSH are pores) and tracked and measured as the SDO masks
(track_regions, statistics). Read by uninformed_debrecen.ipynb.

  python uninformed_debrecen.py parse --sdd DIR
      One observation per day (the closest to 12:00 UT) of DIR/SDD<year>.txt (spots: corrected umbra + penumbra areas,
      positions) and DIR/facSDD<year>.txt (white-light faculae): DIR/sdd_daily.pkl.
  python uninformed_debrecen.py synth --decade DIR --sdd DIR [--cycle23 1996.6 1.549] [--seed 700] [--workers 8]
      Synthetic masks of the model DIR/model/model.json at the days of the catalogue (1024 px, B0 and L0 of the
      Earth), through the extraction of the SDO masks: DIR/debrecen/synthetic_sdd_<seed>.pkl. The only information
      given to the model outside the decade is the start and the amplitude of cycle 23 (SILSO: minimum 1996.6,
      13-month smoothed maxima 212.5 (cycle 22, from 1986.7), 180.3 (23), 116.4 (24)): cycle_starts = [1986.7,
      1996.6, cycle_start, cycle_start + cycle_period], cycle_amp = [1.826, 1.549] + cycle_amp of the model.
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uninformed_masks as um                      # noqa: E402
import uninformed_decade as ud                     # noqa: E402

START = ud.START                                   # t = 0 of the decade (and of every case here)
R_MU = np.sqrt(1 - ud.MU_MIN**2)                   # disc radius of mu = MU_MIN
SURFACE = 1e6 * (1 - ud.MU_MIN)                    # MSH of the sphere with mu > MU_MIN (the visible hemisphere = 1e6)
SILSO = dict(c22_min=1986.7, c23_min=1996.6, c22_amp=212.5 / 116.4, c23_amp=180.3 / 116.4)  # max / cycle 24


# =============================================================================================
# the catalogue
# =============================================================================================
def _noon_keys(path):
    """The time stamp (characters 2-20 of the rows) of the observation closest to 12:00 UT of every day, with B0."""
    best = {}
    with open(path) as fh:
        for line in fh:
            if line[0] != 'h':
                continue
            tok = line.split()
            day = '%s-%s-%s' % tuple(tok[1:4])
            dt = abs(int(tok[4]) + int(tok[5]) / 60 + int(tok[6]) / 3600 - 12)
            if day not in best or dt < best[day][0]:
                best[day] = (dt, line[2:21], '%s:%s:%s' % tuple(tok[4:7]), float(tok[-1]))
    return {v[1]: (k, v[2], v[3]) for k, v in best.items()}


def parse_year(folder, year):
    """Daily rows of one year: {date: dict(time, B0, spots (n x 5: corrected U+P [MSH], lat, lon, LCM, r),
    group (n ids), fac (n x 4: corrected area [MSH], lat, LCM, r), fac_total (corrected, the whole disc))}."""
    out = {}
    path = os.path.join(folder, 'SDD%d.txt' % year)
    keys = _noon_keys(path)
    for key, (day, tm, b0) in keys.items():
        out[day] = dict(time=tm, B0=b0, spots=[], group=[], fac=[], fac_total=np.nan)
    with open(path) as fh:
        for line in fh:
            if line[0] != 's' or line[2:21] not in keys:
                continue
            tok = line.split()
            d = out[keys[line[2:21]][0]]
            # a negative corrected U+P: the penumbra is shared with another spot, whose U+P holds it
            d['spots'].append((max(float(tok[12]), 0.0), float(tok[13]), float(tok[14]), float(tok[15]),
                               float(tok[17])))
            d['group'].append(tok[7])
    fpath = os.path.join(folder, 'facSDD%d.txt' % year)
    if os.path.exists(fpath):
        fkeys = _noon_keys(fpath)
        with open(fpath) as fh:
            for line in fh:
                if line[0] not in 'hf' or line[2:21] not in fkeys:
                    continue
                day = fkeys[line[2:21]][0]
                if day not in out:
                    continue
                tok = line.split()
                if line[0] == 'h':
                    out[day]['fac_total'] = float(tok[11])
                else:
                    out[day]['fac'].append((float(tok[12]), float(tok[13]), float(tok[15]), float(tok[17])))
    for d in out.values():
        d['spots'] = np.array(d['spots'], float).reshape(-1, 5)
        d['fac'] = np.array(d['fac'], float).reshape(-1, 4)
    return out


def run_parse(a):
    years = sorted(int(os.path.basename(p)[3:7]) for p in glob.glob(os.path.join(a.sdd, 'SDD[0-9][0-9][0-9][0-9].txt')))
    cat = {}
    for y in years:
        t0 = time.time()
        cat.update(parse_year(a.sdd, y))
        print('%d: %d days (%.0f s)' % (y, sum(k.startswith(str(y)) for k in cat), time.time() - t0), flush=True)
    pickle.dump(dict(sorted(cat.items())), open(os.path.join(a.sdd, 'sdd_daily.pkl'), 'wb'))
    return 0


def load_sdd(folder):
    return pickle.load(open(os.path.join(os.path.expanduser(folder), 'sdd_daily.pkl'), 'rb'))


def _t(date):
    return float((datetime.strptime(date[:10], '%Y-%m-%d') - datetime.strptime(START, '%Y-%m-%d')).days)


def sdd_day(date, d):
    """A day of the catalogue as the features of a mask (uninformed_decade.day_features): the spots of mu > MU_MIN
    clustered into regions (single linkage, LINK_DEG) and pores (< A_DET MSH)."""
    sp = d['spots']
    # (< 0.1 % of the rows have shifted columns: |lat| > 90, |LCM| > 90 or r outside 0-1)
    sp = sp[(sp[:, 4] >= 0) & (sp[:, 4] < R_MU) & (sp[:, 0] > 0) & (np.abs(sp[:, 1]) <= 90) & (np.abs(sp[:, 3]) <= 90)]
    regions, pores = [], []
    if len(sp):
        vec = um.unit_vector(sp[:, 1], sp[:, 2])
        L0 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(sp[:, 2] - sp[:, 3])))))
        cl = (np.array([1]) if len(sp) == 1 else
              fcluster(linkage(vec, method='single', metric='euclidean'), 2 * np.sin(ud.LINK_DEG * ud.DEG / 2),
                       criterion='distance'))
        for k in np.unique(cl):
            m = cl == k
            a = sp[m, 0]
            v = np.sum(a[:, None] * vec[m], axis=0)
            v /= np.linalg.norm(v)
            lat, lon = np.arcsin(v[2]) / ud.DEG, np.arctan2(v[1], v[0]) / ud.DEG % 360
            if a.sum() < ud.A_DET:
                pores.append(dict(area=a.sum(), vec=v, lat=lat))
                continue
            regions.append(dict(area=a.sum(), n_spots=int(m.sum()), leader=a.max() / a.sum(), lat=lat, lon=lon,
                                vec=v, lonrel=ud.lon_rel(lon, L0), mu=float(np.mean(np.sqrt(1 - sp[m, 4]**2)))))
    fac = d['fac']
    fac = fac[(fac[:, 3] >= 0) & (fac[:, 3] < R_MU) & (fac[:, 0] > 0)]
    return dict(t=_t(date), date=date + 'T' + d['time'], regions=regions, pores=pores,
                ff_sp=sp[:, 0].sum() / SURFACE, ff_fc=fac[:, 0].sum() / SURFACE, surface=SURFACE,
                fac_total=d['fac_total'], fac=d['fac'])


def as_feats(days):
    """Days (catalogue, SDO features or slim synthetic days) with the keys that uninformed_decade.statistics needs
    and that the catalogue has not (plage patches, small-scale plage), and the pores next to a region."""
    out = []
    for f in days:
        f = dict(f)
        f.setdefault('spotless_plage', np.zeros(0))
        f.setdefault('patch_area', np.zeros(0))
        f.setdefault('ff_small', 0.0)
        f.setdefault('small_lat', (np.zeros(len(ud.LAT_BINS) - 1), np.ones(len(ud.LAT_BINS) - 1)))
        f.setdefault('small_mu', (np.zeros(len(ud.MU_BINS) - 1), np.ones(len(ud.MU_BINS) - 1)))
        if 'pores_near' not in f:
            near = [min([ud.ang_dist(np.asarray(p['vec']), np.asarray(r['vec'])) for r in f['regions']] + [180.0])
                    < ud.NEST_DEG for p in f['pores']]
            f['pores_near'] = np.mean(near) if near else np.nan
        out.append(f)
    return out


def case_stats(days):
    """uninformed_decade.statistics of a list of days (sorted in time), with the tracks."""
    F = as_feats(sorted(days, key=lambda f: f['t']))
    tracks = ud.track_regions(F)
    return F, tracks, ud.statistics(F, tracks)


# =============================================================================================
# synthetic masks at the days of the catalogue
# =============================================================================================
def model_cycle23(P, start=SILSO['c23_min'], amp=SILSO['c23_amp']):
    """The model with cycles 22 and 23 from SILSO (starts 1986.7 and `start`, amplitudes 212.5 / 116.4 and `amp`),
    then cycles 24 and 25 of the model (cycle_start, cycle_start + cycle_period, cycle_amp)."""
    c24 = P['cycle_start']
    return dict(P, cycle_starts=[SILSO['c22_min'], float(start), c24, c24 + P['cycle_period']],
                cycle_amp=[SILSO['c22_amp'], float(amp)] + list(P.get('cycle_amp') or [1.0, 1.0]))


def run_synth(a):
    import multiprocessing as mp
    model = json.load(open(os.path.join(a.decade, 'model', 'model.json')))
    P = model_cycle23(um.params(model['P']), *a.cycle23)
    cat = load_sdd(a.sdd)
    tasks = [(_t(d), d + 'T12:00:00', ud.SIZE) for d in cat]
    t = [x[0] for x in tasks]
    out = os.path.join(a.decade, 'debrecen')
    os.makedirs(out, exist_ok=True)
    t_run = time.time()
    init = (P, model['year0'], min(t), max(t), a.seed)
    with mp.get_context('spawn').Pool(a.workers, ud._decade_init, init) as pool:
        days = list(pool.imap(ud._decade_day, tasks, chunksize=8))
    pickle.dump(dict(days=days, P=P, seed=a.seed, model=os.path.join(a.decade, 'model', 'model.json')),
                open(os.path.join(out, 'synthetic_sdd_%d.pkl' % a.seed), 'wb'))
    print('%d days in %.0f s' % (len(days), time.time() - t_run))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    pa = sub.add_parser('parse')
    pa.add_argument('--sdd', required=True)
    s = sub.add_parser('synth')
    s.add_argument('--decade', required=True)
    s.add_argument('--sdd', required=True)
    s.add_argument('--cycle23', type=float, nargs=2, default=[SILSO['c23_min'], SILSO['c23_amp']],
                   help='start (decimal year) and amplitude (relative to cycle 24) of cycle 23')
    s.add_argument('--seed', type=int, default=700)
    s.add_argument('--workers', type=int, default=8)
    a = p.parse_args(argv)
    for k in ('sdd', 'decade'):
        if getattr(a, k, None):
            setattr(a, k, os.path.expanduser(getattr(a, k)))
    return {'parse': run_parse, 'synth': run_synth}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
