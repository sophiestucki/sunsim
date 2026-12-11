#!/usr/bin/env python
"""
pspt_cak: Ca II K intensity of the quiet photosphere, the spots and the faculae identified on SDO/HMI, from the PSPT
images (Precision Solar Photometric Telescope, Mauna Loa; https://lasp.colorado.edu/pspt/data/), averaged over the
whole period at every position of the disc.

Every PSPT Ca II K image (YYYYMMDD.HHMM.HW.K.P.rdc.fits.gz: 2048 x 2048, flat-fielded, the gradient and the quadrant
correction divided out, only the radial limb darkening left, header CENTER_X/Y, XRADIUS/YRADIUS, SOLAR_P0, the CLV fit
C001-C007):
  1. the image is downloaded into --pspt (YYYY/MM/DD/K/, kept);
  2. the HMI continuum (hmi.Ic_noLimbDark_720s, QUALITY 0) closest to the middle of the PSPT exposure (DATE_OBS -
     DATE_END) and its 45 s magnetogram are downloaded (deleted right after), and identified with sunsim.sdo.identify_day
     resampled so that its disc has the radius of the common grid (--size / 2 pixels, ~ the PSPT pixels; noise_th
     scaled to it), with the thresholds given;
  3. both are put on the common grid: --size x --size pixels on the square of the disc (radius size / 2; row 0 =
     south, east on the left, as the maps of sunsim.sdo), outside the disc nothing:
     - HMI: every grid point takes the class of the pixel of the resampled map at the same helioprojective position
       (closest pixel): 1 quiet, 2 network, 3 plage (the faculae of SunSim), 4 spot;
     - PSPT: the intensity at the same position on the disc (bilinear), from the disc centre and the two radii of the
       header, turned by P0 (ORIENTATION: solar north up, found with the command orientation), divided by the CLV fit
       of the header at mu = 1 (I / I_c: the limb darkening stays); the centre of the header is shifted by up to
       --max-shift pixels to the largest correlation of the Ca II K contrast with |B| / mu of HMI (register: the
       header centre is off by ~1-2 px);
     saved in days/<date>/<YYYYMMDD.HHMM>.npz with the correlation, the shift and the time difference.
  4. collect: for every class and every grid point, the mean over all the images of I / I_c and of the contrast
     I / CLV(mu) - 1 (CLV of the header of every image), and the number of images (results/averages.npz,
     results/images.csv). Images with a correlation below --min-corr are left out (clouds, misalignment).
SunSim's three flavours: quiet photosphere = quiet + network (faculae = 'plage'), faculae = plage, spots.

  python pspt_cak.py days --start 2010-05-01 --end 2015-07-01 --manifest CaIIK_Files.txt --out days.txt
  python pspt_cak.py day --date 2012-06-15 --pspt PSPT/ --out OUT --size 1800 --noise-th 8 --B-th 24 --I-th 0.87 \
         --A-th 20 --tmp /tmp
  python pspt_cak.py collect --out OUT --size 1800
  python pspt_cak.py orientation --date 2012-06-15 --pspt PSPT/ --tmp /tmp      (correlation of every orientation)
"""
import argparse
import csv
import functools
import glob
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request

import numpy as np

PSPT_URL = 'https://lasp.colorado.edu/pspt/data'
PSPT_RE = re.compile(r'href="(\d{8}\.\d{4}\.HW\.K\.P\.rdc\.fits\.gz)"')
QUIET, NETWORK, PLAGE, SPOT = 1, 2, 3, 4
IMAGE_NPZ = '[0-9]' * 8 + '.' + '[0-9]' * 4 + '.npz'     # days/<date>/<YYYYMMDD.HHMM>.npz
CLASSES = {'quiet': QUIET, 'network': NETWORK, 'plage': PLAGE, 'spot': SPOT}
#PSPT image -> solar north up: (sign of the P0 rotation, flip of the columns, flip of the rows), set with
#the command orientation (largest correlation with |B| / mu of HMI on 2012-06-15 and
#2013-10-23: turned by +P0, no flip)
ORIENTATION = (1, False, False)
MU_CORR = 0.2                       # the correlation PSPT - HMI is computed on mu > MU_CORR


def _log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# =============================================================================================
# PSPT images
# =============================================================================================
def day_images(date):
    """Names of the PSPT Ca II K images of a day (YYYY-MM-DD), from the index of its K/ folder ([] if none)."""
    y, m, d = date.split('-')
    url = '%s/%s/%s/%s/K/' % (PSPT_URL, y, m, d)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return sorted(set(PSPT_RE.findall(r.read().decode('latin-1'))))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return []
            err = e
        except OSError as e:
            err = e
        time.sleep(10 * (attempt + 1))
    raise err


def pspt_path(folder, name):
    return os.path.join(folder, name[:4], name[4:6], name[6:8], 'K', name)


def fetch_pspt(name, folder):
    """Downloads a PSPT image into folder/YYYY/MM/DD/K/ (nothing if it is there). Returns its path."""
    from sunsim import supergranulation as sg
    path = pspt_path(folder, name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = '%s/%s/%s/%s/K/%s' % (PSPT_URL, name[:4], name[4:6], name[6:8], name)
        for attempt in range(3):
            try:
                sg._download(url, path + '.part', timeout=300)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
        os.replace(path + '.part', path)
    return path


def read_pspt(path):
    """Image (float32, [row, col], row 0 = first row of the FITS) and geometry of a PSPT image: centre (cx, cy) and
    radii (rx, ry) [pixels], p0 [deg], jd (UTC, middle of DATE_OBS - DATE_END), clv (coefficients of the Legendre
    polynomials of 2 mu - 1, C001-C007)."""
    from astropy.io import fits
    from astropy.time import Time
    with fits.open(path) as h:
        data = np.asarray(h[0].data, dtype=np.float32)
        hd = h[0].header
    t0 = Time(hd['DATE_OBS'].rstrip('Z'), format='isot', scale='utc')
    t1 = Time(hd['DATE_END'].rstrip('Z'), format='isot', scale='utc') if 'DATE_END' in hd else t0
    clv = np.array([hd['C%03d' % k] for k in range(1, 8)], dtype=np.float64)
    return data, dict(cx=float(hd['CENTER_X']), cy=float(hd['CENTER_Y']), rx=float(hd['XRADIUS']),
                      ry=float(hd['YRADIUS']), p0=float(hd['SOLAR_P0']), jd=0.5 * (t0.jd + t1.jd), clv=clv,
                      limb_width=float(hd.get('AVGWIDTH', np.nan)))


def clv_of(coeffs, mu):
    """CLV fit of a PSPT header at mu."""
    from numpy.polynomial import legendre
    return legendre.legval(2 * np.asarray(mu, dtype=np.float64) - 1, coeffs)


# =============================================================================================
# the common grid
# =============================================================================================
@functools.lru_cache(maxsize=2)
def grid(size):
    """Disc coordinates of the grid points: X (west > 0), Y (north > 0) in solar radii, row 0 = south, east on the left
    (the frame of the maps of sunsim.sdo), the disc (X^2 + Y^2 < 1) and mu (NaN outside). Cached: do not modify."""
    c = (np.arange(size) + 0.5) / size * 2 - 1
    X, Y = np.meshgrid(c, c)
    r2 = X * X + Y * Y
    disc = r2 < 1
    mu = np.where(disc, np.sqrt(np.clip(1 - r2, 0, None)), np.nan)
    return X, Y, disc, mu


def pspt_on_grid(data, geo, size, orientation=ORIENTATION):
    """PSPT image at the grid points (bilinear; NaN outside the disc): solar (X, Y) turned by sign * P0, then the flips,
    to the offsets of the image from the disc centre, times the radius of each axis."""
    import scipy.ndimage as nd
    sign, flip_x, flip_y = orientation
    X, Y, disc, _ = grid(size)
    th = np.deg2rad(sign * geo['p0'])
    u = X * np.cos(th) - Y * np.sin(th)
    v = X * np.sin(th) + Y * np.cos(th)
    if flip_x:
        u = -u
    if flip_y:
        v = -v
    col, row = geo['cx'] + u * geo['rx'], geo['cy'] + v * geo['ry']
    out = nd.map_coordinates(data, [row[disc], col[disc]], order=1, mode='constant', cval=np.nan)
    img = np.full((size, size), np.nan, dtype=np.float32)
    img[disc] = out
    return img


def hmi_on_grid(day, size):
    """Class of every grid point (0 outside the disc, QUIET, NETWORK, PLAGE, SPOT; spots over plage) and |B| / mu of
    the HMI identification day (sunsim.sdo.identify_day): the pixel of the resampled maps closest to the same
    helioprojective position (X, Y times the radius of the disc seen from SDO)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from sunsim import sdo
    cmap, lmap = day['cont_map'], day['los_map']
    shape = cmap.data.shape
    lo, hi = sdo.disc_square(cmap.data)
    code = np.zeros(day['disc'].shape, dtype=np.uint8)
    code[day['disc']] = QUIET
    code[day['network']] = NETWORK
    code[day['plage']] = PLAGE
    code[day['spot']] = SPOT
    full = np.zeros(shape, dtype=np.uint8)
    full[lo:hi, lo:hi] = np.flip(code)                       # back to the frame of the HMI image
    X, Y, disc, _ = grid(size)
    rs = cmap.rsun_obs.to_value(u.arcsec)
    px, py = cmap.world_to_pixel(SkyCoord(X[disc] * rs * u.arcsec, Y[disc] * rs * u.arcsec,
                                          frame=cmap.coordinate_frame))
    col = np.rint(px.to_value(u.pix)).astype(np.int64)
    row = np.rint(py.to_value(u.pix)).astype(np.int64)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    cls = np.zeros((size, size), dtype=np.uint8)
    b = np.full((size, size), np.nan, dtype=np.float32)
    mu_hmi = sdo.mu_of_map(lmap)
    vals = np.zeros(disc.sum(), dtype=np.uint8)
    vals[ok] = full[row[ok], col[ok]]
    cls[disc] = vals
    bm = np.full(disc.sum(), np.nan, dtype=np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        bm[ok] = np.abs(lmap.data[row[ok], col[ok]]) / mu_hmi[row[ok], col[ok]]
    b[disc] = bm
    return cls, b


def correlation(img, geo, b, size):
    """Correlation of the PSPT Ca II K contrast (I / CLV(mu) - 1) and |B| / mu (clipped at 500 G) on mu > MU_CORR."""
    _, _, _, mu = grid(size)
    with np.errstate(invalid='ignore'):
        c = img / clv_of(geo['clv'], mu) - 1
        ok = np.isfinite(c) & np.isfinite(b) & (mu > MU_CORR)
    if ok.sum() < 100:
        return np.nan
    return float(np.corrcoef(c[ok], np.clip(b[ok], 0, 500))[0, 1])


def register(data, geo, b, size, max_shift=6.0, steps=(1.0, 0.5, 0.25)):
    """Shift (dx, dy) [PSPT pixels] of the disc centre of the header that maximises the correlation with HMI
    (correlation): from (0, 0), the best of the 8 neighbours at distance step until none is better, for every step;
    within max_shift. Returns geo with the centre shifted, dx, dy, the correlation before and after."""
    def corr(dx, dy):
        g = dict(geo, cx=geo['cx'] + dx, cy=geo['cy'] + dy)
        return correlation(pspt_on_grid(data, g, size), g, b, size)
    seen = {(0.0, 0.0): corr(0.0, 0.0)}
    c0 = best = seen[(0.0, 0.0)]
    x = y = 0.0
    if not np.isfinite(c0):
        return geo, 0.0, 0.0, c0, c0
    for step in steps:
        while True:
            moves = [(x + i * step, y + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
            moves = [m for m in moves if max(abs(m[0]), abs(m[1])) <= max_shift]
            for m in moves:
                if m not in seen:
                    seen[m] = corr(*m)
            m = max(moves, key=lambda m: seen[m])
            if not seen[m] > best:
                break
            (x, y), best = m, seen[m]
    return dict(geo, cx=geo['cx'] + x, cy=geo['cy'] + y), x, y, c0, best


# =============================================================================================
# HMI identification of one PSPT image
# =============================================================================================
def hmi_epoch(jd, max_dt):
    """The continuum (QUALITY 0) closest to jd and its closest magnetogram: {'continuum': t_rec, 'magnetogram': t_rec,
    'jd', 'dt' [s]} or None if none within max_dt (or no magnetogram within 45 s of it)."""
    from sunsim import supergranulation as sg
    w = (max_dt + 60) / 86400
    cont = sg.query_records(sg.SERIES['continuum'][0], jd - w, jd + w)
    mag = sg.query_records(sg.SERIES['magnetogram'][0], jd - w - 0.01, jd + w + 0.01)
    if not len(cont) or not len(mag):
        return None
    k, dt = sg.closest(jd, cont['jd'].values)
    if dt[0] > max_dt:
        return None
    km, dm = sg.closest(cont['jd'].values[k[0]], mag['jd'].values)
    if dm[0] > sg.CADENCE_45S:
        return None
    return {'continuum': str(cont['T_REC'].values[k[0]]), 'magnetogram': str(mag['T_REC'].values[km[0]]),
            'jd': float(cont['jd'].values[k[0]]), 'dt': float(dt[0])}


def identify(epoch, tmp, size, thresholds):
    """sunsim.sdo.identify_day of the HMI images of epoch, resampled so that the radius of the disc is size / 2 pixels
    (the files are deleted after reading)."""
    from sunsim import sdo
    from sunsim import supergranulation as sg
    files = sg.fetch_epoch(epoch, tmp)
    try:
        kw = files['continuum'][1]
        r_full = float(kw['RSUN_OBS']) / float(kw['CDELT1'])            # radius of the disc in the 4096 px image
        n = int(round(sdo.FULL_SIZE * (size / 2) / r_full))
        cont = sg.read_record(*files['continuum'])
        mag = sg.read_record(*files['magnetogram'])
    finally:
        for path, _ in files.values():
            if os.path.exists(path):
                os.remove(path)
    return sdo.identify_day(cont, mag, size=n, **thresholds), n


def thresholds_of(a):
    return dict(noise_th=a.noise_th, B_th=a.B_th, I_th=a.I_th, A_th=a.A_th, mu_area=a.mu_area, faculae='plage')


# =============================================================================================
# commands
# =============================================================================================
def run_days(a):
    """The days with a Ca II K image between start and end (excluded), from the manifest of the archive
    (CaIIK_Files.txt: thumbnails YYYY/MM/DD/K/tn/...)."""
    if not os.path.exists(a.manifest):
        urllib.request.urlretrieve(PSPT_URL + '/CaIIK_Files.txt', a.manifest)
    days = set()
    for line in open(a.manifest):
        m = re.match(r'(\d{4})/(\d{2})/(\d{2})/K/', line.strip())
        if m:
            d = '%s-%s-%s' % m.groups()
            if a.start <= d < a.end:
                days.add(d)
    with open(a.out, 'w') as f:
        f.write('\n'.join(sorted(days)) + '\n')
    _log('%d days with Ca II K images from %s to %s: %s' % (len(days), a.start, a.end, a.out))
    return 0


def run_day(a):
    """The PSPT images of one day, each with its HMI identification on the common grid:
    days/<date>/<YYYYMMDD.HHMM>.npz. All the images (--per-day 0), or --per-day of them: the images closest to
    --per-day times equally spaced in the list of the day (1: the middle one) first, the next closest when one has no
    HMI epoch within --max-dt (a gap of HMI), until --per-day are done. What is done is skipped."""
    folder = os.path.join(a.out, 'days', a.date)
    os.makedirs(folder, exist_ok=True)
    names = day_images(a.date)
    if a.per_day:
        targets = np.linspace(0, len(names) - 1, a.per_day + 2)[1:-1]
        names = [names[k] for k in sorted(range(len(names)), key=lambda k: (np.min(np.abs(targets - k)), k))]
    _log('%s: %d PSPT image(s), %s to do' % (a.date, len(names), a.per_day or 'all'))
    thresholds, failed = thresholds_of(a), 0
    for name in names:
        stamp = name[:13]
        out = os.path.join(folder, stamp + '.npz')
        skip = os.path.join(folder, stamp + '.skipped.json')
        if a.per_day and len(glob.glob(os.path.join(folder, IMAGE_NPZ))) >= a.per_day:
            break
        if os.path.exists(out) or os.path.exists(skip):
            continue
        try:
            data, geo = read_pspt(fetch_pspt(name, a.pspt))
            epoch = hmi_epoch(geo['jd'], a.max_dt)
            if epoch is None:
                _log('%s: no HMI continuum + magnetogram within %.0f s, skipped' % (stamp, a.max_dt))
                json.dump({'reason': 'no HMI epoch within %.0f s' % a.max_dt}, open(skip, 'w'))
                continue
            tmp = tempfile.mkdtemp(dir=a.tmp)
            try:
                day, n_hmi = identify(epoch, tmp, a.size, thresholds)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            cls, b = hmi_on_grid(day, a.size)
            geo, dx, dy, corr0, corr = register(data, geo, b, a.size, a.max_shift)
            img = pspt_on_grid(data, geo, a.size)
            i_c = float(clv_of(geo['clv'], 1.0))
            np.savez_compressed(out + '.part.npz', cls=cls, I=(img / i_c).astype(np.float16), clv=geo['clv'] / i_c,
                                jd_pspt=geo['jd'], jd_hmi=epoch['jd'], dt=epoch['dt'], t_rec=epoch['continuum'],
                                t_rec_mag=epoch['magnetogram'], corr=corr, p0=geo['p0'], limb_width=geo['limb_width'],
                                hmi_size=n_hmi, ff_sp=day['ff_sp'], ff_fc=day['ff_fc'], ff_nt=day['ff_nt'],
                                orientation=np.array(ORIENTATION, dtype=float), shift_x=dx, shift_y=dy,
                                corr_header=corr0, name=name)
            os.replace(out + '.part.npz', out)
            _log('%s: HMI %s (dt %.0f s, %d px), shift (%+.2f, %+.2f) px, corr %.3f -> %.3f, ff_sp %.3f %%, '
                 'ff_fc %.2f %%' % (stamp, epoch['continuum'], epoch['dt'], n_hmi, dx, dy, corr0, corr, day['ff_sp'],
                                    day['ff_fc']))
        except Exception as e:                                   # noqa: BLE001 (the next image goes on)
            failed += 1
            _log('%s: FAILED %r' % (stamp, e))
    return 1 if failed else 0


def run_orientation(a):
    """Correlation PSPT - HMI of every orientation of the first image of a day (sign of P0 0 / +1 / -1, flips)."""
    names = day_images(a.date)
    data, geo = read_pspt(fetch_pspt(names[len(names) // 2], a.pspt))
    epoch = hmi_epoch(geo['jd'], a.max_dt)
    tmp = tempfile.mkdtemp(dir=a.tmp)
    try:
        day, _ = identify(epoch, tmp, a.size, thresholds_of(a))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _, b = hmi_on_grid(day, a.size)
    res = []
    for sign in (0, 1, -1):
        for fx in (False, True):
            for fy in (False, True):
                c = correlation(pspt_on_grid(data, geo, a.size, (sign, fx, fy)), geo, b, a.size)
                res.append(((sign, fx, fy), c))
                print('P0 x %+d, flip x %d, flip y %d: corr %.3f' % (sign, fx, fy, c))
    best = max(res, key=lambda r: r[1])
    print('%s (P0 %.2f deg): best orientation %s, corr %.3f' % (names[len(names) // 2], geo['p0'], best[0], best[1]))
    return 0


def run_collect(a):
    """Mean I / I_c and contrast of every class at every grid point over all the images (corr >= min_corr)."""
    files = sorted(glob.glob(os.path.join(a.out, 'days', '*', IMAGE_NPZ)))
    res = os.path.join(a.out, 'results')
    os.makedirs(res, exist_ok=True)
    _, _, disc, mu = grid(a.size)
    n = {k: np.zeros((a.size, a.size), dtype=np.int32) for k in CLASSES}
    sI = {k: np.zeros((a.size, a.size)) for k in CLASSES}
    sC = {k: np.zeros((a.size, a.size)) for k in CLASSES}
    rows, used = [], 0
    for path in files:
        d = np.load(path)
        if d['cls'].shape != (a.size, a.size):
            _log('%s: grid %s, not %d, left out' % (path, d['cls'].shape, a.size))
            continue
        row = {k: (d[k].item() if d[k].ndim == 0 else None) for k in
               ('jd_pspt', 'jd_hmi', 'dt', 'corr', 'corr_header', 'shift_x', 'shift_y', 'p0', 'limb_width', 'ff_sp',
                'ff_fc', 'ff_nt', 't_rec')}
        row['name'] = str(d['name'])
        row['used'] = bool(np.isfinite(row['corr']) and row['corr'] >= a.min_corr)
        rows.append(row)
        if not row['used']:
            continue
        used += 1
        I = d['I'].astype(np.float64)
        with np.errstate(invalid='ignore'):
            C = I / clv_of(d['clv'], mu) - 1
        cls = d['cls']
        for k, code in CLASSES.items():
            m = (cls == code) & np.isfinite(I)
            n[k] += m
            sI[k][m] += I[m]
            sC[k][m] += C[m]
    out = {'mu': mu.astype(np.float32), 'disc': disc, 'size': a.size, 'min_corr': a.min_corr, 'n_images': used}
    for k in CLASSES:
        with np.errstate(invalid='ignore', divide='ignore'):
            out['n_' + k] = n[k]
            out['I_' + k] = np.where(n[k] > 0, sI[k] / n[k], np.nan).astype(np.float32)
            out['C_' + k] = np.where(n[k] > 0, sC[k] / n[k], np.nan).astype(np.float32)
            out['sI_' + k] = sI[k]
            out['sC_' + k] = sC[k]
    np.savez_compressed(os.path.join(res, 'averages.npz'), **out)
    with open(os.path.join(res, 'images.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['name'])
        w.writeheader()
        w.writerows(rows)
    _log('%d images, %d with corr >= %.2f: %s' % (len(rows), used, a.min_corr, res))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('days')
    s.add_argument('--start', required=True)
    s.add_argument('--end', required=True)
    s.add_argument('--manifest', required=True, help='CaIIK_Files.txt of the archive (downloaded if not there)')
    s.add_argument('--out', required=True)
    for name in ('day', 'orientation'):
        s = sub.add_parser(name)
        s.add_argument('--date', required=True)
        s.add_argument('--pspt', required=True, help='folder of the PSPT images (YYYY/MM/DD/K/, kept)')
        s.add_argument('--out', default='.')
        s.add_argument('--size', type=int, default=1800, help='pixels of the common grid (disc diameter)')
        s.add_argument('--per-day', type=int, default=1, help='PSPT images per day (0: all; the middle one(s) first)')
        s.add_argument('--max-dt', type=float, default=900.0, help='[s] largest |t_PSPT - t_HMI|')
        s.add_argument('--max-shift', type=float, default=6.0, help='[PSPT px] largest shift of the centre (register)')
        for k, default in (('noise-th', 8.0), ('B-th', 24.0), ('I-th', 0.89), ('A-th', 20.0), ('mu-area', 0.1)):
            s.add_argument('--' + k, type=float, default=default)
        s.add_argument('--tmp', default=tempfile.gettempdir(), help='HMI files (deleted after every image)')
    s = sub.add_parser('collect')
    s.add_argument('--out', required=True)
    s.add_argument('--size', type=int, default=1800)
    s.add_argument('--min-corr', type=float, default=0.3, help='images with a smaller PSPT - HMI correlation left out')
    a = p.parse_args(argv)
    return {'days': run_days, 'day': run_day, 'orientation': run_orientation, 'collect': run_collect}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
