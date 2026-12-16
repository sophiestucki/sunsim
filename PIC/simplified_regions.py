#!/usr/bin/env python
"""
Simplified active regions of the decade (simplified_regions.dag): every day is identified with one set of thresholds
(sunsim.sdo, as identify_days.py), then the spot and facula (plage) regions are replaced by simpler ones and the cell
filling factors of every scenario of scenarios_simplified.txt are written:

  original : the identification as usual (sunsim.sdo.cell_filling_factors of the pixel masks)
  circular : every region (connected group of pixels, 4-connectivity, as split_plage_network) replaced by a circle on
             the sphere (spherical cap) centred on its centre of gravity, with the same projected area
  sp<N>    : at most N spots (circles), the faculae circular and not limited
  fc<N>    : at most N faculae, the spots circular and not limited
  both<N>  : at most N spots and N faculae

Centre of gravity of a region: mean of the unit vectors of its pixels weighted by their area on the sphere (1 / mu,
mu >= MU_MIN), normalised. Limit of N regions: the two regions with the closest centres are merged (area-weighted
centre, areas added) until N are left (the levels N = 10 ... 1 come from one merging sequence).
Filling factor: every circle covers exactly the projected area (pixels) of its region / group: it takes the free
pixels closest to its centre (angle on the sphere) until it has its n_pix pixels, the spots first (largest first),
then the faculae on the pixels left (a facula around a spot becomes an annulus): no pixel is covered twice, so the
projected filling factors of spots and faculae are those of the identification.

  python simplified_regions.py identify --data SDO_DATA --out OUT --start 2015-07-18 --end 2024-01-29 \
         --scenarios scenarios_simplified.txt --noise-th 8 --B-th 24 --I-th 0.89 --A-th 20 --block 3 --n-blocks 80 \
         --workers 4 [--examples 2015-09-01 ...]
      -> OUT/days/<date>.npz (cells of every scenario) + <date>.json (rows of summary.csv), OUT/examples/<date>.npz
  python simplified_regions.py aggregate --out OUT --scenarios scenarios_simplified.txt --start ... --end ...
      -> OUT/<scenario>/filling_factors_N<n>.npz, summary.csv, parameters.txt (what sunsim.sdo --simulate-only reads)
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np

MU_MIN = 0.1               # smallest mu in the area weights (1 / mu) and the cap sizes (as mu_area of sunsim.sdo)
EXAMPLE_COMBOS = ((0, 0), (10, 10), (5, 10), (1, 1))   # maps of the example days: (max spots, max faculae),
                                                       # 0 = circles without limit
EXAMPLE_BIN = 4                     # example maps binned EXAMPLE_BIN x EXAMPLE_BIN pixels (float16)


def read_scenarios(path):
    """[(name, n_sp, n_fc)] of the scenario file: n = -1 the identification as usual, 0 circles without limit,
    N > 0 at most N circles."""
    out = []
    for line in open(path):
        v = line.split()
        if len(v) >= 3 and not v[0].startswith('#'):
            out.append((v[0], int(v[1]), int(v[2])))
    names = [s[0] for s in out]
    if len(set(names)) != len(names) or not out:
        raise ValueError('%s: no scenario or a name given twice' % path)
    for name, n_sp, n_fc in out:
        if (n_sp < 0) != (n_fc < 0):
            raise ValueError('%s: -1 (identification as usual) for both n_sp and n_fc or none' % name)
    return out


# ------------------------------------------------------------------------------------------------------------------
# geometry: pixels of the maps of sunsim.sdo (frame of identify_day, origin='lower') as unit vectors
# ------------------------------------------------------------------------------------------------------------------
def pixel_coords(a, b, n):
    """Unit vectors (x towards the observer, y = columns, z = rows: the frame of nbspectra.pixel_to_cell_nb with
    origin='lower') of the pixels (rows a, columns b) of an n x n map of the disc."""
    y = -1.0 + (2.0 * np.asarray(b) + 1.0) / n
    z = -1.0 + (2.0 * np.asarray(a) + 1.0) / n
    x = np.sqrt(np.clip(1.0 - y * y - z * z, 0.0, None))
    return x, y, z


def regions(mask, n):
    """The connected groups of a boolean map (4-connectivity): pixels n_pix (projected area), and the vector sums
    V = sum(p / mu) of their pixels (direction = centre of gravity weighted by the area on the sphere)."""
    import scipy.ndimage as nd
    labels, k = nd.label(mask)
    if k == 0:
        return np.zeros(0), np.zeros((0, 3))
    a, b = np.nonzero(labels)
    lab = labels[a, b] - 1
    x, y, z = pixel_coords(a, b, n)
    w = 1.0 / np.maximum(x, MU_MIN)
    npix = np.bincount(lab, minlength=k).astype(float)
    V = np.stack([np.bincount(lab, weights=c * w, minlength=k) for c in (x, y, z)], axis=1)
    return npix, V


def merge_levels(npix, V, levels):
    """Merging of the regions with the closest centres (largest cos of the angle between the centres), two at a time,
    the merged region with the areas added (n_pix and V: the area-weighted centre). Returns {N: (npix, V)} for every
    N of levels (all the regions if there are N or fewer)."""
    levels = sorted({int(N) for N in levels if N > 0}, reverse=True)
    npix, V = np.array(npix, float), np.array(V, float)
    k = len(npix)
    out = {N: (npix.copy(), V.copy()) for N in levels if N >= k}
    todo = [N for N in levels if N < k]
    if not todo:
        return out
    C = V / np.linalg.norm(V, axis=1)[:, None]
    alive = np.ones(k, bool)
    nn = np.empty(k, int)
    nn_cos = np.empty(k)

    def row(i):
        r = C @ C[i]
        r[~alive] = -np.inf
        r[i] = -np.inf
        return r

    for i0 in range(0, k, 512):                          # nearest neighbour of every region (blocks of rows)
        S = C[i0:i0 + 512] @ C.T
        S[np.arange(S.shape[0]), np.arange(i0, i0 + S.shape[0])] = -np.inf
        nn[i0:i0 + 512] = np.argmax(S, axis=1)
        nn_cos[i0:i0 + 512] = S[np.arange(S.shape[0]), nn[i0:i0 + 512]]
    n_alive = k
    while todo:
        p = int(np.argmax(np.where(alive, nn_cos, -np.inf)))
        q = int(nn[p])
        npix[p] += npix[q]
        V[p] += V[q]
        C[p] = V[p] / np.linalg.norm(V[p])
        alive[q] = False
        nn_cos[q] = -np.inf
        n_alive -= 1
        if n_alive > 1:
            r = row(p)
            nn[p] = int(np.argmax(r))
            nn_cos[p] = r[nn[p]]
            cp = C @ C[p]                                # the others closer to the new centre than to their neighbour
            better = alive & (cp > nn_cos)
            better[p] = False
            nn[better] = p
            nn_cos[better] = cp[better]
            for i in np.flatnonzero(alive & ((nn == q) | (nn == p))):    # their neighbour moved or disappeared
                if i != p:
                    r = row(i)
                    nn[i] = int(np.argmax(r))
                    nn_cos[i] = r[nn[i]]
        while todo and n_alive == todo[0]:
            out[todo.pop(0)] = (npix[alive].copy(), V[alive].copy())
    return out


def paint(npix, V, free, cells2):
    """Coverage map (n x n float32) of the circles of the regions (npix, V), largest first: every circle takes the
    pixels closest to its centre V / |V| (angle on the sphere) among those still free (free: the uncovered fraction
    of every pixel, 0 outside the cells; updated) until it covers its n_pix pixels: a spherical cap of the projected
    area of its region (an annulus if a circle painted before, e.g. a spot under a facula, is inside). Returns
    (coverage, pixels that could not be painted: the free disc exhausted, none in practice)."""
    n = free.shape[0]
    cov = np.zeros((n, n), np.float32)
    lost = 0.0
    dA = (2.0 / n)**2
    for i in np.argsort(-np.asarray(npix), kind='stable'):
        m = float(npix[i])
        c = V[i] / np.linalg.norm(V[i])
        area = m * dA / max(c[0], MU_MIN)
        half = 1.5 * np.sqrt(area / np.pi) + 4.0 / n     # half width of the box [disc radii]
        while True:
            b0, b1 = max(int((c[1] - half + 1) * n / 2), 0), min(int(np.ceil((c[1] + half + 1) * n / 2)), n)
            a0, a1 = max(int((c[2] - half + 1) * n / 2), 0), min(int(np.ceil((c[2] + half + 1) * n / 2)), n)
            f = free[a0:a1, b0:b1]
            A, B = np.nonzero(f > 0)
            whole = (a0, a1, b0, b1) == (0, n, 0, n)
            fA = f[A, B]
            if fA.sum() >= m or whole:
                break
            half *= 2
        x, y, z = pixel_coords(A + a0, B + b0, n)
        order = np.argsort(-(c[0] * x + c[1] * y + c[2] * z), kind='stable')
        cum = np.cumsum(fA[order])
        k = int(np.searchsorted(cum, m))                 # pixels order[:k] fully, order[k] partly
        if k >= len(order):
            lost += m - (cum[-1] if len(cum) else 0.0)
            k = len(order)
            take = fA[order]
        else:
            take = fA[order[:k + 1]].copy()
            take[-1] = m - (cum[k - 1] if k > 0 else 0.0)
            order = order[:k + 1]
        rows, cols = A[order] + a0, B[order] + b0
        cov[rows, cols] += take
        free[rows, cols] -= take
    np.clip(free, 0, None, out=free)
    return cov, lost


def disc_percent(ff, npix_cell):
    """Projected filling factor of the disc [%] of cell filling factors (pixel-weighted mean over the cells)."""
    return 100.0 * float(np.sum(ff * npix_cell) / np.sum(npix_cell))


def binned(img, k=EXAMPLE_BIN):
    n = img.shape[0] // k * k
    return img[:n, :n].reshape(n // k, k, n // k, k).mean(axis=(1, 3)).astype(np.float16)


# ------------------------------------------------------------------------------------------------------------------
# one day
# ------------------------------------------------------------------------------------------------------------------
def simplify_day(res, n_rings, scenarios, example=False):
    """Cell filling factors of every scenario from one identification (sunsim.sdo._identify_resampled): the spot
    circles of the scenario first, then its facula circles on the pixels left free.
    Returns (ff (n_scenarios, 2, n_cells) float32, rows {scenario: summary row}, example maps or None, pixels lost)."""
    from sunsim import sdo, nbspectra
    spot = np.asarray(res['spot'], bool)
    fac = np.asarray(res['facula'], bool)
    n = spot.shape[0]
    if spot.shape != (n, n):
        raise ValueError('maps of %s: not square' % (spot.shape,))
    cells, npix_cell = sdo.cell_projection(spot.shape, n_rings)
    cells2 = cells.reshape(n, n)
    in_grid = cells2 >= 0
    spot &= in_grid                                      # the pixels the cells see
    fac &= in_grid & ~spot

    combos = [(s[1], s[2]) for s in scenarios if s[1] >= 0] + (list(EXAMPLE_COMBOS) if example else [])
    levels = {N for cb in combos for N in cb if N > 0}
    base = {}
    for kind, mask in (('sp', spot), ('fc', fac)):
        npix, V = regions(mask, n)
        base[kind] = {0: (npix, V)}
        base[kind].update(merge_levels(npix, V, levels))

    lost = 0.0
    done = {}                                            # (n_sp, n_fc) -> (ff_sp, ff_fc) of the cells, images
    for n_sp in sorted({cb[0] for cb in combos}):
        free = in_grid.astype(np.float32)
        sp_img, l = paint(*base['sp'][n_sp], free, cells2)
        lost += l
        for n_fc in sorted({cb[1] for cb in combos if cb[0] == n_sp}):
            fc_img, l = paint(*base['fc'][n_fc], free.copy(), cells2)
            lost += l
            ff_sp, ff_fc = nbspectra.maps_to_cells_nb(cells, sp_img.ravel(), fc_img.ravel(), npix_cell, False)
            imgs = (binned(sp_img), binned(fc_img)) if example and (n_sp, n_fc) in EXAMPLE_COMBOS else None
            done[n_sp, n_fc] = (ff_sp.astype(np.float32), ff_fc.astype(np.float32),
                                float(sp_img.sum()), float(fc_img.sum()), imgs)
        del sp_img, free

    ff = np.zeros((len(scenarios), 2, len(npix_cell)), np.float32)
    rows = {}
    n_disc = float(np.sum(npix_cell))
    for i, (name, n_sp, n_fc) in enumerate(scenarios):
        if n_sp < 0:
            sp, fc = sdo.cell_filling_factors(dict(spot=spot, facula=fac), n_rings)
            pix_sp, pix_fc, k_sp, k_fc = spot.sum(), fac.sum(), len(base['sp'][0][0]), len(base['fc'][0][0])
        else:
            sp, fc, pix_sp, pix_fc, _ = done[n_sp, n_fc]
            k_sp, k_fc = len(base['sp'][n_sp][0]), len(base['fc'][n_fc][0])
        ff[i] = sp, fc
        rows[name] = dict(ff_sp=disc_percent(sp, npix_cell), ff_fc=disc_percent(fc, npix_cell),
                          ff_sp_pix=100.0 * pix_sp / n_disc, ff_fc_pix=100.0 * pix_fc / n_disc,
                          n_spots=int(k_sp), n_plages=int(k_fc))
    images = None
    if example:
        images = {'sp_orig': binned(spot.astype(np.float32)), 'fc_orig': binned(fac.astype(np.float32))}
        for (n_sp, n_fc), v in done.items():
            if v[4] is not None:
                images['sp_%d_%d' % (n_sp, n_fc)], images['fc_%d_%d' % (n_sp, n_fc)] = v[4]
    return ff, rows, images, lost


def process_day(task):
    """Identification of one day and its scenarios (run in a worker process): OUT/days/<date>.npz and .json."""
    from sunsim import sdo
    data, out, day, t, files, size, n_rings, params, scenarios, example = task
    date = day.strftime('%Y-%m-%d')
    try:
        maps = sdo._read_with_retries(data, day, files=files)
    except OSError as e:
        return ('skipped', date, 'images not readable (%s)' % str(e).splitlines()[0][:120])
    cont_map, los_map = sdo._resample(*maps, size)
    del maps
    mu = sdo.mu_of_map(los_map)
    res = sdo._identify_resampled(cont_map, los_map, mu, **params)
    del cont_map, los_map, mu
    t0 = time.time()
    ff, rows, images, lost = simplify_day(res, n_rings, scenarios, example)
    for r in rows.values():
        r.update(t=t, date=date)
    np.savez_compressed(os.path.join(out, 'days', date + '.npz'), ff=ff)
    if images is not None:
        np.savez_compressed(os.path.join(out, 'examples', date + '.npz'), **images)
    with open(os.path.join(out, 'days', date + '.json'), 'w') as f:  # written last: the day is done
        json.dump(dict(rows=rows, lost_pix=lost, seconds_simplify=time.time() - t0), f)
    return rows


def days_of_period(data, start, end, magnetogram):
    from sunsim import sdo
    index = sdo._hmi_index(data, magnetogram)
    t0, t1 = datetime.strptime(start, '%Y-%m-%d'), datetime.strptime(end, '%Y-%m-%d')
    days, day = [], t0
    while day < t1:
        files = index.get(day.strftime('%Y%m%d'))
        if files is not None:
            days.append((day, float((day - t0).days), files))
        day += timedelta(days=1)
    return days


def identify(a):
    from sunsim import sdo
    scenarios = read_scenarios(a.scenarios)
    params = dict(noise_th=a.noise_th, B_th=a.B_th, I_th=a.I_th, A_th=a.A_th, mu_area=a.mu_area, faculae='plage')
    for sub in ('days', 'examples'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    days = days_of_period(a.data, a.start, a.end, a.magnetogram)
    mine = np.array_split(np.arange(len(days)), a.n_blocks)[a.block]
    examples = set(a.examples or [])
    todo = []
    for k in mine:
        day, t, files = days[k]
        date = day.strftime('%Y-%m-%d')
        ex = date in examples and not os.path.exists(os.path.join(a.out, 'examples', date + '.npz'))
        if ex or not os.path.exists(os.path.join(a.out, 'days', date + '.json')):
            todo.append((a.data, a.out, day, t, files, a.size, a.n_rings, params, scenarios, date in examples))
    print('block %d / %d: %d days, %d to do, %d scenarios, set %s, %d worker(s)'
          % (a.block, a.n_blocks, len(mine), len(todo), len(scenarios), sdo.set_label(params), a.workers), flush=True)
    t_start, skipped = time.time(), 0

    def report(r, k):
        nonlocal skipped
        if isinstance(r, tuple):
            skipped += 1
            print('%s: %s, skipped' % (r[1], r[2]), flush=True)
            return
        o, c = r['original'], r.get('circular', r['original'])
        el = time.time() - t_start
        print('[%d/%d] %s: ff_sp %.3f %% (circles %.3f), ff_fc %.3f %% (circles %.3f), %d spots, %d plages | %.0f s, '
              '~%.0f min left' % (k, len(todo), o['date'], o['ff_sp'], c['ff_sp'], o['ff_fc'], c['ff_fc'],
                                  o['n_spots'], o['n_plages'], el, el / k * (len(todo) - k) / 60), flush=True)

    if a.workers == 1:
        for k, task in enumerate(todo, 1):
            report(process_day(task), k)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for k, r in enumerate(pool.map(process_day, todo), 1):
                report(r, k)
    print('block %d done: %d days in %.1f h, %d skipped' % (a.block, len(todo), (time.time() - t_start) / 3600, skipped))
    return 1 if skipped else 0


def aggregate(a):
    """filling_factors_N<n>.npz, summary.csv and parameters.txt of every scenario (groups of GROUP scenarios at a
    time: the cells of all the days of a group in memory)."""
    scenarios = read_scenarios(a.scenarios)
    dates = sorted(f[:-5] for f in os.listdir(os.path.join(a.out, 'days')) if f.endswith('.json'))
    t0, t1 = datetime.strptime(a.start, '%Y-%m-%d'), datetime.strptime(a.end, '%Y-%m-%d')
    dates = [d for d in dates if t0 <= datetime.strptime(d, '%Y-%m-%d') < t1]
    info = {d: json.load(open(os.path.join(a.out, 'days', d + '.json'))) for d in dates}
    missing = [d for d in dates if any(s[0] not in info[d]['rows'] for s in scenarios)]
    if missing:
        raise SystemExit('%d days without all the scenarios (e.g. %s): run identify again for them'
                         % (len(missing), missing[0]))
    print('%d days, %d scenarios' % (len(dates), len(scenarios)), flush=True)
    GROUP = 8
    names = [s[0] for s in scenarios]
    for g in range(0, len(scenarios), GROUP):
        group = list(range(g, min(g + GROUP, len(scenarios))))
        cells = None
        for k, d in enumerate(dates):
            ff = np.load(os.path.join(a.out, 'days', d + '.npz'))['ff']
            if ff.shape[0] != len(scenarios):
                raise SystemExit('%s: %d scenarios in the file, %d in %s' % (d, ff.shape[0], len(scenarios),
                                                                            a.scenarios))
            if cells is None:
                cells = np.zeros((len(group), 2, len(dates), ff.shape[2]), np.float32)
            cells[:, :, k] = ff[group]
        for j, i in enumerate(group):
            name, n_sp, n_fc = scenarios[i]
            folder = os.path.join(a.out, name)
            os.makedirs(folder, exist_ok=True)
            rows = [info[d]['rows'][name] for d in dates]
            np.savez(os.path.join(folder, 'filling_factors_N%d.npz' % a.n_rings),
                     times=np.array([r['t'] for r in rows]), dates=np.array(dates), N_rings=a.n_rings,
                     ff_sp=cells[j, 0], ff_fc=cells[j, 1])
            with open(os.path.join(folder, 'summary.csv'), 'w') as f:
                f.write('t,date,ff_sp,ff_fc,ff_nt,n_spots,n_plages,ff_sp_pix,ff_fc_pix\n')
                for r in rows:
                    f.write('%g,%s,%.6f,%.6f,0,%d,%d,%.6f,%.6f\n' % (r['t'], r['date'], r['ff_sp'], r['ff_fc'],
                                                                     r['n_spots'], r['n_plages'], r['ff_sp_pix'],
                                                                     r['ff_fc_pix']))
            with open(os.path.join(folder, 'parameters.txt'), 'w') as f:
                f.write('scenario = %s\nn_sp = %d\nn_fc = %d\n(-1: identification as usual, 0: circles without '
                        'limit)\nstart = %s\nend = %s\nn_rings = %d\nidentification = %s\n'
                        % (name, n_sp, n_fc, a.start, a.end, a.n_rings, a.out))
            print('%s: %d days -> %s' % (name, len(dates), folder), flush=True)
    lost = sum(info[d].get('lost_pix', 0) for d in dates)
    print('pixels of circles outside the disc over the period: %g' % lost)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='what', required=True)
    i = sub.add_parser('identify')
    i.add_argument('--data', required=True)
    i.add_argument('--size', type=int, default=4096)
    for k, default in (('noise-th', 8.0), ('B-th', 24.0), ('I-th', 0.89), ('A-th', 20.0), ('mu-area', 0.1)):
        i.add_argument('--' + k, type=float, default=default)
    i.add_argument('--magnetogram', choices=['45s', '720s'], default='45s')
    i.add_argument('--block', type=int, required=True)
    i.add_argument('--n-blocks', type=int, required=True)
    i.add_argument('--workers', type=int, default=1)
    i.add_argument('--examples', nargs='*', default=[], help='dates (YYYY-MM-DD) whose maps are written')
    g = sub.add_parser('aggregate')
    for q in (i, g):
        q.add_argument('--out', required=True)
        q.add_argument('--start', required=True)
        q.add_argument('--end', required=True)
        q.add_argument('--n-rings', type=int, default=60)
        q.add_argument('--scenarios', required=True)
    a = p.parse_args(argv)
    return identify(a) if a.what == 'identify' else aggregate(a)


if __name__ == '__main__':
    sys.exit(main())
