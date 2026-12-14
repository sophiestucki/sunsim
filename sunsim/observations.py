"""
Comparison of a simulation of the Sun (from the SDO/HMI maps, sunsim.sdo) with the observations:
  photometry   : total solar irradiance of SORCE/TIM (LISIRD level-3 daily csv, 2015-2020, or IDL .sav, 2003-2020) and
                 TSIS-1/TIM (LISIRD daily csv, 2018-); the uncertainty of the daily value from the csv (_tim_sigma)
  spectroscopy : HARPS-N solar telescope (csv of the public release: rv, fwhm, bis_span, contrast), averaged per day

Times. The simulation is given in days since `start` (the epochs of make_sdo_maps(epoch='days'), t = 0 the day `start`
at 00:00 UTC); the observations in JD (UTC). Simulation and observations are matched by day: the day number of the
simulation is floor(t), the one of an observation floor(JD - JD(start 00:00)) (+ shift, see best_shift_match).

Statistics (as in the 10-year comparison, Stucki et al.):
  mad(x) = median(|x - median(x)|) (not scaled by 1.4826), rms(x) = sqrt(mean((x - mean(x))^2)) (= np.std(x)).
  Photometry: the observed TSI and the simulated flux are both divided by their mean over the matched days, the
  residual is 1e6 (obs/<obs> - sim/<sim>) [ppm].
  RV (and fwhm, bis, contrast): the median of all the simulation and of all the daily HARPS-N values is removed; the
  series are cut at the HARPS-N interventions (instrumental periods) and, in every period, the shift of the days
  (-1, 0, +1) that gives the smallest rms of obs - sim is kept and the residual is obs - sim - median(obs - sim) (one
  offset per period).

Typical use (see tutorial/tutorial_sdo.ipynb):

    from sunsim import observations as obs
    harps = obs.load_harpsn(path_csv, start='2015-07-18')
    sorce, tsis = obs.load_sorce(path_csv, start='2015-07-18'), obs.load_tsis(path_csv, start='2015-07-18')
    cuts = obs.load_interventions(path_txt, start='2015-07-18')
    phot = [obs.compare_photometry(sorce, t_sim, flux_sim), obs.compare_photometry(tsis, t_sim, flux_sim)]
    rv = obs.compare_rv(harps, t_sim, rv_sim, interventions=cuts)
    obs.print_summary(phot, rv)
    obs.plot_comparison(phot, rv)

The files are found with sunsim.local_path: keys 'harpsn_sun', 'sorce_tsi', 'tsis_tsi', 'harpsn_interventions'.
"""
from datetime import datetime

import numpy as np

__all__ = ['mad', 'rms', 'jd_of_date', 'load_harpsn', 'load_neid', 'sun_barycentric_rv', 'differential_extinction_rv', 'daily_average', 'load_sorce', 'load_tsis', 'load_interventions',
           'match_days', 'best_shift_match', 'compare_photometry', 'compare_rv', 'compare_rv_exposures', 'print_summary',
           'photometry_offsets', 'plot_photometry_comparison', 'plot_rv_comparison', 'plot_comparison', 'plot_correlation',
           'sweep_stats', 'load_sweep_stats', 'best_sets', 'plot_sweep_heatmaps', 'plot_sweep_parameters', 'PARAM_LABELS']

COLOURS = {'sim': '#ea8642', 'harpsn': '#102e37', 'sorce': '#102e37', 'tsis': '#918AE5', 'res': '#4d4d4d'}
# names of the thresholds of the sweep in the figures
PARAM_LABELS = {'T_sp': r'$\Delta T_s$', 'I_th': r'$I_{th}$', 'A_th': r'$A_{th}$', 'noise_th': r'$\mathrm{noise}_{th}$',
                'B_sat': r'$B_{sat}$', 'B_th': r'$B_{th}$', 'B_fc': r'$B_{fc}$'}


# ----------------------------------------------------------------------------------------------------------------------
# statistics and times
# ----------------------------------------------------------------------------------------------------------------------

def mad(x):
    """Median absolute deviation, median(|x - median(x)|) (not scaled to a gaussian sigma). NaN are ignored."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def rms(x):
    """Root mean square around the mean, sqrt(mean((x - mean(x))^2)) (= np.std(x)). NaN are ignored."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean((x - np.mean(x)) ** 2))) if len(x) else np.nan


def jd_of_date(date):
    """JD (UTC) of a date at 00:00: 'YYYY-MM-DD', a datetime / date, or a JD (number, returned as it is)."""
    if isinstance(date, (int, float, np.floating, np.integer)):
        return float(date)
    if isinstance(date, str):
        date = datetime.strptime(date[:10], '%Y-%m-%d')
    # JD of 1970-01-01 00:00 = 2440587.5
    return 2440587.5 + (datetime(date.year, date.month, date.day) - datetime(1970, 1, 1)).days


def _days(jd, start):
    """Days since start (00:00 UTC) of JD values."""
    return np.asarray(jd, dtype=np.float64) - jd_of_date(start)


def _cut(d, start, end):
    """Keep the epochs of the dict d (key 'jd', all the arrays of the same length) between start and end (JD or dates)."""
    jd = d['jd']
    keep = np.ones(len(jd), bool)
    if start is not None:
        keep &= jd >= jd_of_date(start)
    if end is not None:
        keep &= jd < jd_of_date(end) + 1                  # the whole last day
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == jd.shape else v) for k, v in d.items()}


# ----------------------------------------------------------------------------------------------------------------------
# observations
# ----------------------------------------------------------------------------------------------------------------------

def load_harpsn(path, start, end=None, t_start=None, daily=True, quality=False):
    """HARPS-N solar telescope, csv of the public release (columns bjd [BJD - 2400000], rv, fwhm, bis_span [km/s],
    contrast, obs_quality, data_quality, ...).
    start : origin of the days (the `start` of the simulation, t = 0), 'YYYY-MM-DD'
    end, t_start : keep only the observations between t_start (default start) and end (dates; default all)
    daily : True (default) returns the averages per day (daily_average), False every observation
    quality : True keeps only the observations with data_quality = 1 (False: all, as in the 10-year comparison)
    Returns a dict: 'name', 'jd' (UTC at the Earth, middle of the exposure), 't' (days since start; daily: the middle of
    the day, day + 0.5), 'rv', 'fwhm', 'bis' [m/s], 'contrast' and, daily, their standard deviations in the day 'rv_err',
    'fwhm_err', 'bis_err', 'contrast_err' and the number of observations 'n' (not daily: the errors of every exposure,
    same names, and 'jd_start' (UTC) and 'texp' [s] of every exposure).
    The bjd of the release is barycentric for a target in the direction of the Sun: ~500 s (1 AU / c) before the
    exposure at the Earth. The times come from the start of the exposure in file_root (HARPN.YYYY-MM-DDTHH-MM-SS.sss,
    UTC) and texp when they are there, otherwise from bjd (-(TDB - UTC) only: ~8 min early)."""
    import pandas as pd
    data = pd.read_csv(path)
    if quality and 'data_quality' in data:
        data = data[data['data_quality'] == 1]
    data = data.sort_values('bjd')
    jd_start = texp = None
    if 'file_root' in data and 'texp' in data:
        iso = data['file_root'].astype(str).str.extract(r'(\d{4}-\d\d-\d\dT\d\d)-(\d\d)-(\d\d(?:\.\d+)?)')
        if not iso.isna().any().any():
            from astropy.time import Time
            jd_start = Time(list(iso[0] + ':' + iso[1] + ':' + iso[2]), format='isot', scale='utc').jd
            texp = np.asarray(data['texp'], dtype=np.float64)
    if jd_start is not None:
        jd = jd_start + texp / 2 / 86400
    else:
        bjd = np.asarray(data['bjd'], dtype=np.float64) + 2400000.0
        # BJD (TDB) -> JD (UTC): -(TDB - UTC), 69.184 s since 2017 (68.184 s before)
        try:
            from astropy.time import Time
            jd = Time(bjd, format='jd', scale='tdb').utc.jd
        except Exception:                               # no astropy / no leap-second table: the 2017 value
            jd = bjd - 69.184 / 86400
    out = {'name': 'HARPS-N', 'jd': jd,
           'rv': 1e3 * np.asarray(data['rv'], dtype=np.float64),
           'fwhm': 1e3 * np.asarray(data['fwhm'], dtype=np.float64),
           'bis': 1e3 * np.asarray(data['bis_span'], dtype=np.float64),
           'contrast': np.asarray(data['contrast'], dtype=np.float64)}
    if not daily:                                       # the errors of every exposure (daily: the scatter in the day)
        for k, col, scale in (('rv', 'rv_err', 1e3), ('fwhm', 'fwhm_err', 1e3), ('bis', 'bis_span_err', 1e3),
                              ('contrast', 'contrast_err', 1.0)):
            if col in data:
                out[k + '_err'] = scale * np.asarray(data[col], dtype=np.float64)
        # the RV of the DRS (barycentric, BERV applied) and its corrections [m/s] (sun_barycentric_rv)
        for k in ('rv_raw', 'berv', 'berv_bary_to_helio', 'rv_diff_extinction'):
            if k in data:
                out[k] = 1e3 * np.asarray(data[k], dtype=np.float64)
        if jd_start is not None:
            out['jd_start'], out['texp'] = jd_start, texp
    out = _cut(out, t_start if t_start is not None else start, end)
    out['t'] = _days(out['jd'], start)
    return daily_average(out, start) if daily else out


HORIZONS_URL = 'https://ssd.jpl.nasa.gov/api/horizons.api'
TNG_SITE = (342.1106, 28.7540, 2.387)        # HARPS-N, TNG (La Palma): E-longitude [deg], latitude [deg], altitude [km]
KPNO_SITE = (248.399438, 31.958092, 2.091)   # NEID, WIYN (Kitt Peak): OBSLON, OBSLAT, OBSALT of the L2 headers


def _horizons_vectors(jd_utc, center, vec_table, vec_corr, site=None, chunk=50, retries=3, timeout=120):
    """State vectors of the Sun (JPL Horizons, ICRF, km and km/s) at the times jd_utc (JD UTC) relative to center
    ('500@0': the Solar system barycentre; 'coord@399' with site = (E-lon, lat, alt) of the observer). Returns an
    array (n_times, n_columns) of the columns after the date (X, Y, Z, VX, VY, VZ[, LT, RG, RR])."""
    import json
    import time
    import urllib.parse
    import urllib.request
    jd_utc = np.atleast_1d(np.asarray(jd_utc, dtype=np.float64))
    rows = []
    for k in range(0, len(jd_utc), chunk):
        q = {'format': 'json', 'COMMAND': "'10'", 'EPHEM_TYPE': "'VECTORS'", 'CENTER': "'%s'" % center,
             'TLIST': ' '.join("'%.9f'" % t for t in jd_utc[k:k + chunk]), 'TLIST_TYPE': "'JD'", 'TIME_TYPE': "'UT'",
             'VEC_TABLE': "'%s'" % vec_table, 'VEC_CORR': "'%s'" % vec_corr, 'OUT_UNITS': "'KM-S'",
             'REF_SYSTEM': "'ICRF'", 'REF_PLANE': "'FRAME'", 'CSV_FORMAT': "'YES'", 'VEC_LABELS': "'NO'",
             'OBJ_DATA': "'NO'"}
        if site is not None:
            q.update({'COORD_TYPE': "'GEODETIC'", 'SITE_COORD': "'%.6f,%.6f,%.4f'" % tuple(site)})
        url = HORIZONS_URL + '?' + urllib.parse.urlencode(q)
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    text = json.loads(r.read().decode())['result']
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * (attempt + 1))
        if '$$SOE' not in text:
            raise RuntimeError('JPL Horizons: no ephemeris in the answer:\n' + text[-2000:])
        lines = text.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()
        rows += [[float(x) for x in line.split(',')[2:] if x.strip()] for line in lines]
    out = np.array(rows, dtype=np.float64)
    if len(out) != len(jd_utc):
        raise RuntimeError('JPL Horizons gave %d epochs for %d times' % (len(out), len(jd_utc)))
    return out


def sun_barycentric_rv(jd_utc, site=TNG_SITE):
    """Velocity of the Sun relative to the Solar system barycentre along the line of sight [m/s, > 0 away from the
    observer], from JPL Horizons, at the times jd_utc (JD UTC, e.g. the middle of every HARPS-N exposure). As eq. 1 of
    Haywood et al. (2016) with the observer in place of Vesta: the RV of the DRS (rv_raw, barycentric: the barycentric
    velocity of the Earth, berv, already applied) minus this velocity is the RV in the rest frame of the Sun (what
    berv_bary_to_helio of the release does).
    The velocity is the one of the Sun when the light received at jd_utc was emitted (jd_utc - light time) and the line
    of sight is the apparent direction of the Sun from the observer (site: E-longitude, latitude [deg], altitude [km]).
    Returns a dict: 'v' [m/s], 'lt' (light time [s]) and 'rr' (range rate of the Sun relative to the observer [m/s]:
    the whole velocity of the Sun seen from the observer, the Earth's motion included)."""
    jd_utc = np.atleast_1d(np.asarray(jd_utc, dtype=np.float64))
    topo = _horizons_vectors(jd_utc, 'coord@399', 3, 'LT', site=site)           # observer -> Sun, light-time corrected
    los = topo[:, :3] / np.linalg.norm(topo[:, :3], axis=1)[:, None]
    lt = topo[:, 6]
    bary = _horizons_vectors(jd_utc - lt / 86400.0, '500@0', 2, 'NONE')           # Sun / barycentre at the emission
    return {'v': 1e3 * np.sum(bary[:, 3:6] * los, axis=1), 'lt': lt, 'rr': 1e3 * topo[:, 8]}


def load_neid(path, date, end=None, k_extinction=0.1, snr_window=1200.0, min_snr_ratio=0.98):
    """NEID solar feed (WIYN, Kitt Peak) exposures of the UTC days date to end, from csv of the NEID archive (solarl2: the
    TAP table or the csv of the web interface; columns obsdate, exptime, ccfrvmod, dvrms, extsnr, flagged), or from a
    folder of <YYYY-MM-DD>.csv. The RV as the HARPS-N RV in the rest frame of the Sun (rv_raw - v_sun (JPL) -
    rv_diff_extinction): ccfrvmod (DRS v1.5.3, barycorrpy in solar mode) is already in the rest frame of the Sun (its
    SSBRV = -(range rate of the Sun from JPL Horizons at Kitt Peak) - 631.78 m/s, to 1.4 cm/s over 2.6 h on 2021-05-25),
    the differential extinction (differential_extinction_rv at KPNO_SITE, k = k_extinction: the median of the k of the
    HARPS-N release in 2021-05 and 06; no measured k at Kitt Peak) is removed.
    Returns a dict of arrays [m/s]: 'jd' (middle of the exposure, UTC), 'jd_start', 'texp', 'rv' (ccfrvmod minus the
    differential extinction), 'rv_err' (dvrms), 'rv_drs' (ccfrvmod), 'rv_diff_extinction', 'extsnr', 'snr_ratio' (extsnr
    / the highest extsnr of the day within +- snr_window / 2 [s]: extsnr has steps of a few % on clear days), 'flagged'
    and 'good' (flagged = 0 and snr_ratio >= min_snr_ratio: no clouds, as obs_quality of HARPS-N)."""
    import os
    import pandas as pd
    from astropy.time import Time
    if os.path.isdir(path):
        days = pd.date_range(date, end or date).strftime('%Y-%m-%d')
        files = [os.path.join(path, d + '.csv') for d in days if os.path.exists(os.path.join(path, d + '.csv'))]
        if not files:
            raise FileNotFoundError('no <YYYY-MM-DD>.csv of %s to %s in %s' % (date, end or date, path))
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    else:
        d = pd.read_csv(path)
    if 'obsjd' not in d:                     # csv of the web interface: obsdate only (start of the exposure, UTC)
        d['obsjd'] = Time(list(d['obsdate'].astype(str)), format='iso', scale='utc').jd
    day = d['obsdate'].astype(str).str[:10]
    keep = (day >= date) & (day <= (end or date))
    d, day = d[keep].sort_values('obsjd'), day[keep]
    day = day[d.index].values
    jd = d['obsjd'].values + d['exptime'].values / 2 / 86400
    snr = d['extsnr'].values.astype(np.float64)
    ratio = np.ones(len(d))
    for dd in np.unique(day):
        m = np.flatnonzero(day == dd)
        for i in m:
            ratio[i] = snr[i] / snr[m[np.abs(jd[m] - jd[i]) <= snr_window / 2 / 86400]].max()
    ext = differential_extinction_rv(jd, site=KPNO_SITE, k=k_extinction)
    rv = 1e3 * d['ccfrvmod'].values
    return {'name': 'NEID', 'jd': jd, 'jd_start': d['obsjd'].values, 'texp': d['exptime'].values, 'rv': rv - ext,
            'rv_err': 1e3 * d['dvrms'].values, 'rv_drs': rv, 'rv_diff_extinction': ext, 'extsnr': snr,
            'snr_ratio': ratio, 'flagged': d['flagged'].values,
            'good': (d['flagged'].values == 0) & (ratio >= min_snr_ratio)}


def differential_extinction_rv(jd_utc, site=TNG_SITE, k=0.1, n=201, u1=0.45, u2=0.25):
    """RV of the differential extinction across the disc of the Sun in the atmosphere (Collier Cameron et al. 2019)
    [m/s] at the times jd_utc (JD UTC) from site (E-lon, lat [deg], alt [km]): the rotation velocity of the disc
    (Snodgrass & Ulrich 1990, B0 included) weighted by quadratic limb darkening (u1, u2) and by 10^(-0.4 k X(z)), z the
    zenith angle of every point of the disc (n x n points; X of Kasten & Young 1989), minus the same without extinction.
    k: extinction coefficient [mag/airmass]. With the k of every day it gives rv_diff_extinction of the HARPS-N release
    (r > 0.999 on 2021-05/06; k = 0.07 to 0.17, median 0.10). Needs astropy and sunpy."""
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, get_body
    from astropy.time import Time
    from sunpy.coordinates import sun

    jd_utc = np.atleast_1d(np.asarray(jd_utc, dtype=np.float64))
    loc = EarthLocation(lon=site[0] * u.deg, lat=site[1] * u.deg, height=site[2] * u.km)
    t = Time(jd_utc, format='jd', scale='utc')
    s = get_body('sun', t, loc)
    z0 = np.pi / 2 - s.transform_to(AltAz(obstime=t, location=loc)).alt.rad
    ha = (t.sidereal_time('apparent', longitude=loc.lon) - s.ra).wrap_at(180 * u.deg).rad
    q = np.arctan2(np.sin(ha), np.tan(np.deg2rad(site[1])) * np.cos(s.dec.rad) - np.sin(s.dec.rad) * np.cos(ha))
    pa, b0, rho = sun.P(t).rad, sun.B0(t).rad, sun.angular_radius(t).to(u.rad).value
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))   # x to the solar west, y to the solar north
    on = x ** 2 + y ** 2 < 1
    x, y = x[on], y[on]
    mu = np.sqrt(1 - x ** 2 - y ** 2)
    limb = 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2
    airmass = lambda z: 1 / (np.cos(z) + 0.50572 * (96.07995 - np.rad2deg(z)) ** -1.6364)
    out = np.zeros(len(jd_utc))
    for i in range(len(jd_utc)):
        s2 = (y * np.cos(b0[i]) + mu * np.sin(b0[i])) ** 2              # sin^2 of the heliographic latitude
        omega = np.deg2rad(14.713 - 2.396 * s2 - 1.787 * s2 ** 2) / 86400.0
        v = omega * 6.957e8 * x * np.cos(b0[i])                          # > 0 on the west limb (receding)
        up = y * np.cos(pa[i] - q[i]) + x * np.sin(pa[i] - q[i])         # towards the zenith [solar radii]
        w = limb * 10 ** (-0.4 * k * airmass(z0[i] - rho[i] * up))
        out[i] = np.sum(w * v) / np.sum(w) - np.sum(limb * v) / np.sum(limb)
    return out


def daily_average(obs, start, keys=('rv', 'fwhm', 'bis', 'contrast')):
    """Average per UTC day of the observations obs (load_harpsn(daily=False)): the mean of every key, its standard
    deviation in the day (ddof=1, NaN with one observation) as key + '_err', the number of observations 'n', 't' the
    middle of the day (days since start, day + 0.5) and 'jd' its JD."""
    day = np.floor(_days(obs['jd'], start)).astype(np.int64)
    days, inv, n = np.unique(day, return_inverse=True, return_counts=True)
    out = {'name': obs.get('name', ''), 't': days + 0.5, 'jd': jd_of_date(start) + days + 0.5, 'n': n}
    for k in keys:
        x = obs[k]
        s = np.bincount(inv, weights=x, minlength=len(days))
        s2 = np.bincount(inv, weights=x * x, minlength=len(days))
        mean = s / n
        with np.errstate(invalid='ignore', divide='ignore'):
            var = (s2 - n * mean ** 2) / (n - 1)
        out[k] = mean
        out[k + '_err'] = np.where(n > 1, np.sqrt(np.maximum(var, 0)), np.nan)
    return out


def _tim_sigma(d):
    """Uncertainty [W/m^2] of the daily TSI at 1 AU of a LISIRD TIM csv (d: DataFrame), for the variation from day to
    day: sqrt(instrument_precision_1au^2 + solar_standard_deviation_1au^2), the noise of the instrument and the standard
    deviation of the measurements in the day. Left out: instrument_accuracy_1au (absolute calibration, the same offset
    every day, removed when the TSI is divided by its mean) and measurement_uncertainty_1au (the three in quadrature,
    dominated by the accuracy). None if the columns are not there."""
    cols = ('instrument_precision_1au (W/m^2)', 'solar_standard_deviation_1au (W/m^2)')
    if not all(c in d for c in cols):
        return None
    return np.hypot(np.asarray(d[cols[0]], dtype=np.float64), np.asarray(d[cols[1]], dtype=np.float64))


def _load_tim_csv(path, name, start, end, t_start):
    """TSI of a LISIRD TIM daily csv (columns 'time (Julian Date)', 'tsi_1au (W/m^2)', and the uncertainties of
    _tim_sigma when they are there); values <= 0 removed."""
    import pandas as pd
    d = pd.read_csv(path)
    out = {'name': name, 'jd': np.asarray(d['time (Julian Date)'], dtype=np.float64),
           'tsi': np.asarray(d['tsi_1au (W/m^2)'], dtype=np.float64)}
    sigma = _tim_sigma(d)
    if sigma is not None:
        out['tsi_err'] = sigma
    keep = np.isfinite(out['tsi']) & (out['tsi'] > 0)
    out = _cut({k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in out.items()},
               t_start if t_start is not None else start, end)
    out['t'] = _days(out['jd'], start)
    return out


def load_sorce(path, start, end=None, t_start=None):
    """SORCE/TIM total solar irradiance: LISIRD level-3 daily csv (sorce_tsi_24hr_l3.csv, as load_tsis, with 'tsi_err')
    or IDL .sav (variables time [JD], tsi [W/m^2], no uncertainty); values <= 0 removed.
    Returns a dict 'name', 'jd', 't' (days since start), 'tsi' and, from the csv, 'tsi_err' [W/m^2] (_tim_sigma)."""
    if str(path).lower().endswith('.csv'):
        return _load_tim_csv(path, 'SORCE/TIM', start, end, t_start)
    from scipy.io import readsav
    d = readsav(path)
    jd, tsi = np.asarray(d['time'], dtype=np.float64), np.asarray(d['tsi'], dtype=np.float64)
    keep = np.isfinite(tsi) & (tsi > 0)
    out = _cut({'name': 'SORCE/TIM', 'jd': jd[keep], 'tsi': tsi[keep]}, t_start if t_start is not None else start, end)
    out['t'] = _days(out['jd'], start)
    return out


def load_tsis(path, start, end=None, t_start=None):
    """TSIS-1/TIM total solar irradiance, LISIRD daily csv (columns 'time (Julian Date)', 'tsi_1au (W/m^2)' and, when
    they are there, the uncertainties of _tim_sigma); values <= 0 removed.
    Returns a dict 'name', 'jd', 't' (days since start), 'tsi' and, with the uncertainties, 'tsi_err' [W/m^2]."""
    return _load_tim_csv(path, 'TSIS-1', start, end, t_start)


def load_interventions(path, start):
    """Dates of the HARPS-N interventions (text file, one 'YYYY-MM-DD' per line) in days since start (sorted)."""
    dates = np.atleast_1d(np.loadtxt(path, dtype=str))
    return np.sort(np.array([jd_of_date(d) for d in dates]) - jd_of_date(start))


# ----------------------------------------------------------------------------------------------------------------------
# matching and comparison
# ----------------------------------------------------------------------------------------------------------------------

def match_days(t_obs, t_sim, shift=0):
    """Indices (i_obs, i_sim) of the observations and the simulated epochs of the same day: floor(t_sim) =
    floor(t_obs + shift) (times in days since start). The first epoch of a day is used when there are several."""
    d_obs = np.floor(np.asarray(t_obs, dtype=np.float64) + shift).astype(np.int64)
    d_sim = np.floor(np.asarray(t_sim, dtype=np.float64)).astype(np.int64)
    _, i_obs, i_sim = np.intersect1d(d_obs, d_sim, assume_unique=False, return_indices=True)
    return i_obs, i_sim


def best_shift_match(t_obs, y_obs, t_sim, y_sim, shifts=(-1, 0, 1)):
    """match_days for every shift of the observed days and the one with the smallest rms(y_obs - y_sim).
    Returns i_obs, i_sim, shift (empty arrays and NaN if no day matches)."""
    best = (np.zeros(0, int), np.zeros(0, int), np.nan, np.inf)
    for s in shifts:
        io, i_s = match_days(t_obs, t_sim, s)
        if len(io) == 0:
            continue
        r = rms(np.asarray(y_obs)[io] - np.asarray(y_sim)[i_s])
        if r < best[3]:
            best = (io, i_s, s, r)
    return best[:3]


def compare_photometry(tsi, t_sim, flux_sim, shift=0):
    """Observed TSI (load_sorce / load_tsis) against the simulated flux (t_sim in days since start), matched by day.
    Both are divided by their mean over the matched days. Returns a dict: 'name', 't' (simulated epochs of the matched
    days), 'obs', 'sim' [ppm, 1e6 (x/<x> - 1)], 'obs_err' [ppm] (tsi['tsi_err'] / <obs>; NaN without it), 'res' = obs -
    sim [ppm], 'mad', 'rms' (of res), 'mad_obs', 'rms_obs' (of obs), 'n', and 'offset' [ppm]: 1e6 (<sim matched> / <sim all> - 1), added to sim by the plots so that several
    instruments are on the same scale (the mean of the whole simulation; obs: see photometry_offsets)."""
    t_sim, flux_sim = np.asarray(t_sim, dtype=np.float64), np.asarray(flux_sim, dtype=np.float64)
    io, i_s = match_days(tsi['t'], t_sim, shift)
    out = {'name': tsi.get('name', 'TSI'), 'n': len(io)}
    if len(io) == 0:
        return {**out, 't': np.zeros(0), 'obs': np.zeros(0), 'sim': np.zeros(0), 'obs_err': np.zeros(0),
                'res': np.zeros(0), 'mad': np.nan, 'rms': np.nan, 'mad_obs': np.nan, 'rms_obs': np.nan, 'offset': 0.0}
    o, s = tsi['tsi'][io], flux_sim[i_s]
    obs, sim = 1e6 * (o / o.mean() - 1), 1e6 * (s / s.mean() - 1)
    err = 1e6 * tsi['tsi_err'][io] / o.mean() if 'tsi_err' in tsi else np.full(len(io), np.nan)
    res = obs - sim
    return {**out, 't': t_sim[i_s], 'obs': obs, 'sim': sim, 'obs_err': err, 'res': res, 'mad': mad(res),
            'rms': rms(res), 'mad_obs': mad(obs), 'rms_obs': rms(obs), 'offset': 1e6 * (s.mean() / np.nanmean(flux_sim) - 1)}


def _periods(t, cuts):
    """Index of the instrumental period of every time t (cuts: days of the interventions)."""
    return np.searchsorted(np.sort(np.asarray(cuts, dtype=np.float64)), t, side='right')


def compare_rv(harps, t_sim, y_sim, quantity='rv', interventions=None, shifts=(-1, 0, 1)):
    """Daily HARPS-N values (load_harpsn) of quantity ('rv', 'fwhm', 'bis' [m/s] or 'contrast') against the simulation
    (t_sim in days since start, y_sim in the same unit), see the module docstring: medians removed, one period per
    interval between the interventions, the best day shift and one offset per period.
    Returns a dict: 'quantity', 't' (days of the observations + shift), 'obs', 'obs_err', 'sim', 'res', 'period' (index
    of the instrumental period of every point), 'mad', 'rms' (of res), 'mad_obs', 'rms_obs' (of obs), 'reduction' [%] =
    100 (rms_obs - rms) / rms_obs, 'n', 'interventions' (the ones inside the observations) and 'periods': a list of
    dicts (start, end, n_sim, n_obs, n, shift, offset, rms, mad)."""
    t_sim, y_sim = np.asarray(t_sim, dtype=np.float64), np.asarray(y_sim, dtype=np.float64)
    t_obs, y_obs = np.asarray(harps['t'], dtype=np.float64), np.asarray(harps[quantity], dtype=np.float64)
    err = np.asarray(harps.get(quantity + '_err', np.full(len(t_obs), np.nan)), dtype=np.float64)
    ok = np.isfinite(y_obs)
    t_obs, y_obs, err = t_obs[ok], y_obs[ok], err[ok]
    ok = np.isfinite(y_sim)
    t_sim, y_sim = t_sim[ok], y_sim[ok]
    y_obs = y_obs - np.median(y_obs)
    y_sim = y_sim - np.median(y_sim)

    cuts = np.zeros(0) if interventions is None else np.sort(np.asarray(interventions, dtype=np.float64))
    if len(t_obs):
        cuts = cuts[(cuts > t_obs.min()) & (cuts < t_obs.max())]
    p_obs, p_sim = _periods(t_obs, cuts), _periods(t_sim, cuts)
    edges = np.concatenate(([t_obs.min() if len(t_obs) else 0], cuts, [t_obs.max() if len(t_obs) else 0]))

    cols = {k: [] for k in ('t', 'obs', 'obs_err', 'sim', 'res', 'period')}
    periods = []
    for p in range(len(cuts) + 1):
        mo = np.where(p_obs == p)[0]
        ms = np.where((p_sim == p) & (t_sim >= edges[0]) & (t_sim <= edges[-1]))[0]   # inside the observations
        io, i_s, shift = best_shift_match(t_obs[mo], y_obs[mo], t_sim[ms], y_sim[ms], shifts)
        info = {'start': edges[p], 'end': edges[p + 1], 'n_sim': len(ms), 'n_obs': len(mo), 'n': len(io),
                'shift': shift, 'offset': np.nan, 'rms': np.nan, 'mad': np.nan}
        if len(io):
            o, s = y_obs[mo][io], y_sim[ms][i_s]
            d = o - s
            info.update(offset=float(np.median(d)), rms=rms(d), mad=mad(d))
            cols['t'].append(t_obs[mo][io] + shift)
            cols['obs'].append(o)
            cols['obs_err'].append(err[mo][io])
            cols['sim'].append(s)
            cols['res'].append(d - np.median(d))
            cols['period'].append(np.full(len(io), p))
        periods.append(info)
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    out.update(quantity=quantity, n=len(out['res']), interventions=cuts, periods=periods,
               mad=mad(out['res']), rms=rms(out['res']), mad_obs=mad(out['obs']), rms_obs=rms(out['obs']))
    out['reduction'] = 100 * (out['rms_obs'] - out['rms']) / out['rms_obs'] if out['n'] else np.nan
    return out


def compare_rv_exposures(obs, y_sim, quantity='rv', interventions=None):
    """Every HARPS-N exposure (load_harpsn(daily=False), or any dict with 't' and quantity) against the simulated value
    of the same exposure, y_sim (same length as obs['t']: e.g. the simulation at the SDO epoch closest to every
    exposure), without averaging per day. Medians removed, one offset per instrumental period (interventions, days
    since start), as compare_rv but without day shifts. Returns the dict of compare_rv ('t', 'obs', 'obs_err', 'sim',
    'res', 'period', 'mad', 'rms', 'mad_obs', 'rms_obs', 'reduction', 'n', 'quantity', 'interventions', 'periods'), so that
    print_summary, plot_rv_comparison and plot_correlation work with it."""
    t = np.asarray(obs['t'], dtype=np.float64)
    y_obs = np.asarray(obs[quantity], dtype=np.float64)
    y_sim = np.asarray(y_sim, dtype=np.float64)
    if len(y_sim) != len(t):
        raise ValueError('y_sim must have one value per exposure (%d), got %d' % (len(t), len(y_sim)))
    err = np.asarray(obs.get(quantity + '_err', np.full(len(t), np.nan)), dtype=np.float64)
    ok = np.isfinite(y_obs) & np.isfinite(y_sim)
    t, y_obs, y_sim, err = t[ok], y_obs[ok] - np.median(y_obs[ok]), y_sim[ok] - np.median(y_sim[ok]), err[ok]
    cuts = np.zeros(0) if interventions is None else np.sort(np.asarray(interventions, dtype=np.float64))
    if len(t):
        cuts = cuts[(cuts > t.min()) & (cuts < t.max())]
    period = _periods(t, cuts)
    edges = np.concatenate(([t.min() if len(t) else 0], cuts, [t.max() if len(t) else 0]))
    res = np.full(len(t), np.nan)
    periods = []
    for p in range(len(cuts) + 1):
        m = period == p
        info = {'start': edges[p], 'end': edges[p + 1], 'n_sim': int(m.sum()), 'n_obs': int(m.sum()), 'n': int(m.sum()),
                'shift': 0, 'offset': np.nan, 'rms': np.nan, 'mad': np.nan}
        if m.any():
            d = y_obs[m] - y_sim[m]
            res[m] = d - np.median(d)
            info.update(offset=float(np.median(d)), rms=rms(d), mad=mad(d))
        periods.append(info)
    out = {'t': t, 'obs': y_obs, 'obs_err': err, 'sim': y_sim, 'res': res, 'period': period, 'quantity': quantity,
           'n': len(t), 'interventions': cuts, 'periods': periods, 'mad': mad(res), 'rms': rms(res),
           'mad_obs': mad(y_obs), 'rms_obs': rms(y_obs)}
    out['reduction'] = 100 * (out['rms_obs'] - out['rms']) / out['rms_obs'] if out['n'] else np.nan
    return out


def print_summary(photometry=(), rv=None):
    """Prints the MAD and RMS of the residuals (and of the observations) of compare_photometry (one dict or a list) and
    compare_rv (one dict or a list), and the periods of compare_rv."""
    if isinstance(photometry, dict):
        photometry = [photometry]
    for ph in photometry:
        print('%-10s %4d days  residuals: MAD %7.1f ppm  RMS %7.1f ppm   (observed: MAD %7.1f  RMS %7.1f ppm)'
              % (ph['name'], ph['n'], ph['mad'], ph['rms'], ph['mad_obs'], ph['rms_obs']))
    for r in ([] if rv is None else [rv] if isinstance(rv, dict) else rv):
        unit = '' if r['quantity'] == 'contrast' else ' m/s'
        for i, p in enumerate(r['periods']):
            print('  period %2d: %7.1f -> %7.1f  sim %4d  obs %4d  matched %4d  shift %4s  RMS %.3f%s'
                  % (i, p['start'], p['end'], p['n_sim'], p['n_obs'], p['n'], p['shift'], p['rms'], unit))
        print('%-10s %4d days  residuals: MAD %.3f%s  RMS %.3f%s   (observed: MAD %.3f  RMS %.3f%s; RMS reduced by %.1f %%)'
              % (r['quantity'].upper(), r['n'], r['mad'], unit, r['rms'], unit, r['mad_obs'], r['rms_obs'], unit,
                 r['reduction']))


# ----------------------------------------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------------------------------------

def _x(t, t0):
    return np.asarray(t, dtype=np.float64) - t0


def photometry_offsets(photometry):
    """Offsets [ppm] (obs, sim) of every instrument (compare_photometry, a list) that put them on a common scale. The
    simulation: its 'offset' (the mean of the whole simulation). The observations: the first instrument with data its
    'offset'; every other one so that its median over the days common with the first one is the median of the first
    one over these days (its 'offset' if no common day). Returns a list of (obs, sim) offsets."""
    out, ref = [], None
    for ph in photometry:
        off_obs = off_sim = ph['offset']
        if ph['n'] and ref is not None:
            _, i_ref, i = np.intersect1d(np.floor(ref['t']), np.floor(ph['t']), return_indices=True)
            if len(i):
                off_obs = float(np.median(ref['obs'][i_ref] + ref['offset']) - np.median(ph['obs'][i]))
        elif ph['n']:
            ref = ph
        out.append((off_obs, off_sim))
    return out


def plot_photometry_comparison(photometry, ax=None, ax_res=None, t0=0.0, colours=None, align=True, sim_label='SunSim',
                               stats=True):
    """Observed and simulated TSI variations [ppm] (compare_photometry: one dict or a list, one per instrument) on ax
    and the residuals on ax_res (optional). align: adds the offsets of photometry_offsets (common scale: the mean of the
    whole simulation, the instruments with the same median on their common days). t0: subtracted from the times (days
    since start) on the x axis. Returns ax, ax_res."""
    import matplotlib.pyplot as plt
    if isinstance(photometry, dict):
        photometry = [photometry]
    if ax is None:
        _, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'hspace': 0, 'height_ratios': [2, 1]})
    defaults = [COLOURS['sorce'], COLOURS['tsis'], '#2a9d8f', '#e76f51']
    offsets = photometry_offsets(photometry) if align else [(0.0, 0.0)] * len(photometry)
    for k, (ph, (off_obs, off_sim)) in enumerate(zip(photometry, offsets)):
        if ph['n'] == 0:
            continue
        c = (colours or {}).get(ph['name'], defaults[k % len(defaults)])
        x = _x(ph['t'], t0)
        label = ph['name'] + ('  (res. RMS %.0f ppm, MAD %.0f ppm)' % (ph['rms'], ph['mad']) if stats else '')
        ax.plot(x, ph['obs'] + off_obs, 'o-', color=c, alpha=0.5, label='TSI: ' + label)
        ax.plot(x, ph['sim'] + off_sim, 's-', color=COLOURS['sim'], alpha=0.5, label=sim_label if k == 0 else None)
        if ax_res is not None:
            ax_res.plot(x, ph['res'], 'o', color=c, alpha=0.6)
    ax.axhline(0, color='k', alpha=0.1)
    ax.set_ylabel('TSI variability [ppm]')
    ax.legend(ncols=2)
    if ax_res is not None:
        ax_res.axhline(0, color='k', alpha=0.2)
        ax_res.set_ylabel('Res. [ppm]')
    return ax, ax_res


def plot_rv_comparison(rv, ax=None, ax_res=None, t0=0.0, obs_label='HARPS-N', sim_label='SunSim', stats=True,
                       interventions=True):
    """Daily HARPS-N and simulated values (compare_rv) on ax, residuals on ax_res (optional); vertical lines at the
    interventions. Returns ax, ax_res."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'hspace': 0, 'height_ratios': [2, 1]})
    q = rv['quantity']
    unit = '' if q == 'contrast' else r' [m$\,$s$^{-1}$]'
    x = _x(rv['t'], t0)
    err = np.where(np.isfinite(rv['obs_err']), rv['obs_err'], 0)
    ax.errorbar(x, rv['obs'], yerr=err, marker='o', linestyle='-', color=COLOURS['harpsn'], alpha=0.3, label=obs_label)
    ax.plot(x, rv['sim'], 's-', color=COLOURS['sim'], alpha=0.9, label=sim_label)
    ax.axhline(0, color='k', alpha=0.1)
    ax.set_ylabel('%s variability%s' % ('RV' if q == 'rv' else q.upper() if q != 'contrast' else 'Contrast', unit))
    ax.legend(ncols=2)
    if stats and rv['n']:
        scale, u = (100, r'cm$\,$s$^{-1}$') if q != 'contrast' else (1, '')
        ax.text(0.01, 0.75, 'Res. RMS: %.2f %s\nRes. MAD: %.2f %s' % (rv['rms'] * scale, u, rv['mad'] * scale, u),
                transform=ax.transAxes, color=COLOURS['sim'], fontsize='large',
                bbox=dict(facecolor='white', edgecolor='none', pad=3))
    axes = [ax] + ([ax_res] if ax_res is not None else [])
    if ax_res is not None:
        ax_res.plot(x, rv['res'], 'o', color=COLOURS['res'], alpha=0.7)
        ax_res.axhline(0, color='k', alpha=0.2)
        ax_res.set_ylabel('Res.%s' % unit)
    if interventions:
        for a in axes:
            for c in rv['interventions']:
                a.axvline(c - t0, color='k', alpha=0.2, linewidth=1)
    return ax, ax_res


def _comparison_series(data, colours=None, obs_label='HARPS-N'):
    """(label, colour, dict) of every non-empty comparison (compare_photometry / compare_rv: one dict or a list), with
    the colours of plot_photometry_comparison / plot_rv_comparison."""
    data = [data] if isinstance(data, dict) else list(data)
    defaults = [COLOURS['sorce'], COLOURS['tsis'], '#2a9d8f', '#e76f51']
    out = []
    for k, d in enumerate(data):
        if d['n'] == 0:
            continue
        if 'quantity' in d:
            out.append((obs_label, (colours or {}).get(obs_label, COLOURS['harpsn']), d))
        else:
            out.append((d['name'], (colours or {}).get(d['name'], defaults[k % len(defaults)]), d))
    return out


def plot_residual_histogram(data, ax=None, bins=30, unit='', colours=None, obs_label='HARPS-N'):
    """Histograms of the residuals 'res' (compare_photometry / compare_rv: one dict or a list), common bins, the RMS of
    every case in the legend, square axes. The legend goes in the upper corner (left or right) with the lowest bars
    under it, and the y axis is just high enough for these bars to stay below it. unit: written after the RMS and in
    the x label. Returns ax."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    series = _comparison_series(data, colours, obs_label)
    if np.isscalar(bins) and series:
        allres = np.concatenate([d['res'] for _, _, d in series])
        bins = np.linspace(allres.min(), allres.max(), int(bins) + 1)
    ax.set_box_aspect(1)                                 # square, as plot_obs_vs_sim
    counts = []
    for label, c, d in series:
        n, edges, _ = ax.hist(d['res'], bins=bins, histtype='step', color=c, linewidth=2,
                              label='%s\nRMS %.3g %s' % (label, d['rms'], unit))
        counts.append(n)
    ax.set_xlabel('Res.%s' % (' [%s]' % unit if unit else ''))
    ax.set_ylabel('N')
    if not counts:
        return ax
    counts = np.max(counts, axis=0)
    ax.set_ylim(0, 1.05 * counts.max())
    renderer = ax.figure.canvas.get_renderer()
    best = None
    for loc in ('upper left', 'upper right'):
        leg = ax.legend(loc=loc, fontsize='x-small', handlelength=1.2, handletextpad=0.5, borderaxespad=0.3)
        bb = leg.get_window_extent(renderer)
        x0, x1 = bb.transformed(ax.transData.inverted()).intervalx
        y0 = bb.transformed(ax.transAxes.inverted()).y0
        under = counts[(edges[1:] > x0) & (edges[:-1] < x1)]
        top = max(1.05 * counts.max(), (under.max() if len(under) else 0) / max(y0 - 0.03, 0.3))
        if best is None or top < best[1]:
            best = (loc, top)
    ax.legend(loc=best[0], fontsize='x-small', handlelength=1.2, handletextpad=0.5, borderaxespad=0.3)
    ax.set_ylim(0, best[1])
    return ax


def plot_obs_vs_sim(data, ax=None, unit='', colours=None, obs_label='HARPS-N', sim_label='SunSim'):
    """Simulated against observed values (compare_photometry / compare_rv: one dict or a list) with the line y = x.
    The simulation is obs - res: the simulation itself for the photometry, the simulation plus the offset of its
    instrumental period for compare_rv, so that the distance to y = x is the residual. Returns ax."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    series = _comparison_series(data, colours, obs_label)
    for label, c, d in series:
        c = COLOURS['sim'] if 'quantity' in d and not (colours or {}).get(label) else c   # RV: the SunSim orange
        ax.plot(d['obs'], d['obs'] - d['res'], 'o', color=c, alpha=0.4, label=label)
    if series:
        allv = np.concatenate([np.concatenate([d['obs'], d['obs'] - d['res']]) for _, _, d in series])
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)          # margin
        ax.plot([lo, hi], [lo, hi], 'k-', alpha=0.6, label='y = x')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    u = ' [%s]' % unit if unit else ''
    ax.set_xlabel('%s%s' % ('Observed' if len(series) != 1 else series[0][0], u))
    ax.set_ylabel('%s%s' % (sim_label, u))
    ax.legend(loc='upper left', fontsize='small')
    return ax


def plot_comparison(photometry=None, rv=None, start=None, t0=0.0, figsize=(15, 9), save=None, **kw):
    """Figure of the comparison: TSI and its residuals (photometry: compare_photometry, one dict or a list) and RV (or
    another quantity) and its residuals (rv: compare_rv, one dict or a list), panels sharing the time axis.
    start: the date of t = 0, written in the label of the time axis. save: file name. Returns fig, axes."""
    import matplotlib.pyplot as plt
    blocks = []
    if photometry is not None and len(photometry if not isinstance(photometry, dict) else [photometry]):
        blocks.append(('ph', photometry))
    for r in ([] if rv is None else [rv] if isinstance(rv, dict) else rv):
        blocks.append(('rv', r))
    if not blocks:
        raise ValueError('nothing to plot: give photometry and/or rv')
    fig, axes = plt.subplots(2 * len(blocks), 1, sharex=True, figsize=figsize,
                             gridspec_kw={'hspace': 0, 'height_ratios': [2, 1] * len(blocks)})
    for k, (kind, data) in enumerate(blocks):
        a, ar = axes[2 * k], axes[2 * k + 1]
        if kind == 'ph':
            plot_photometry_comparison(data, a, ar, t0=t0, **kw)
        else:
            plot_rv_comparison(data, a, ar, t0=t0, **kw)
    axes[-1].set_xlabel('Time [days since %s]' % start if start is not None else 'Time [days]')
    fig.align_ylabels(axes)
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches='tight')
    return fig, axes


def plot_correlation(rv, ax=None, label=None):
    """Simulated against observed values (compare_rv) with the 1:1 line. Returns ax."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.plot(rv['obs'], rv['sim'], 'o', color=COLOURS['sim'], alpha=0.5)
    lo = np.nanmin([rv['obs'].min(), rv['sim'].min()]) if rv['n'] else 0
    hi = np.nanmax([rv['obs'].max(), rv['sim'].max()]) if rv['n'] else 1
    ax.plot([lo, hi], [lo, hi], 'k-', alpha=0.4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    unit = '' if rv['quantity'] == 'contrast' else r' [m$\,$s$^{-1}$]'
    ax.set_xlabel('%s observed%s' % (label or rv['quantity'], unit))
    ax.set_ylabel('%s simulated%s' % (label or rv['quantity'], unit))
    if rv['n'] > 2:
        ax.set_title('Pearson r = %.3f' % np.corrcoef(rv['obs'], rv['sim'])[0, 1])
    return ax


# ----------------------------------------------------------------------------------------------------------------------
# parameter sweeps: statistics of every set, table of all the sets, figures (as the optimisation of the thresholds)
# ----------------------------------------------------------------------------------------------------------------------

def _read_series(folder):
    """The time series written by sdo.simulate_sdo_sets in folder: {'time', 'ff_sp', 'ff_fc', 'lc', 'rv', ...}."""
    import os
    ff = np.loadtxt(os.path.join(folder, 'ff.txt'), ndmin=2)
    out = {'time': ff[:, 0], 'ff_sp': ff[:, 1], 'ff_fc': ff[:, 2]}
    for k in ('lc', 'rv', 'fwhm', 'bis', 'contrast'):
        path = os.path.join(folder, '%s.txt' % k)
        if os.path.exists(path):
            out[k] = np.loadtxt(path, ndmin=2)[:, 1]
    return out


def sweep_stats(folder, start, harps=None, sorce=None, tsis=None, interventions=None, window=None, max_ff_fc=20.0,
                max_ff_sp=5.0, shifts=(-1, 0, 1), params=None, save=True):
    """MAD and RMS of the residuals of one simulated set (a folder of simulate_sdo_sets) against the observations given
    (load_harpsn, load_sorce, load_tsis; None: not compared): RV, FWHM and BIS (compare_rv: one offset per instrumental
    period of interventions, best day shift among shifts) and the TSI (compare_photometry).
    window    : (first, last) dates: only the epochs in this window (e.g. ('2021-01-01', '2024-01-01'))
    max_ff_fc, max_ff_sp : the epochs with more faculae / spots [% of the disc] are left out (bad HMI images)
    params    : dict saved with the statistics (the thresholds of the set, T_sp, ...)
    save      : write folder/stats.json
    Returns a dict: the params, 'n_epochs', 'n_removed', and for every observable '<q>_rms', '<q>_mad', '<q>_n',
    '<q>_obs_rms' (q = rv, fwhm, bis, sorce, tsis; [m/s] or [ppm])."""
    import json
    import os
    s = _read_series(folder)
    keep = np.ones(len(s['time']), bool)
    if window is not None:
        keep &= (s['time'] >= jd_of_date(window[0]) - jd_of_date(start)) & \
                (s['time'] < jd_of_date(window[1]) - jd_of_date(start) + 1)
    bad = (s['ff_fc'] > max_ff_fc) | (s['ff_sp'] > max_ff_sp)
    out = dict(params or {})
    out.update(n_epochs=int(np.sum(keep & ~bad)), n_removed=int(np.sum(keep & bad)))
    keep &= ~bad
    t = s['time'][keep]
    if harps is not None:
        for q in ('rv', 'fwhm', 'bis'):
            if q in s:
                r = compare_rv(harps, t, s[q][keep], quantity=q, interventions=interventions, shifts=shifts)
                out.update({'%s_rms' % q: r['rms'], '%s_mad' % q: r['mad'], '%s_n' % q: int(r['n']),
                            '%s_obs_rms' % q: r['rms_obs']})
    for name, tsi in (('sorce', sorce), ('tsis', tsis)):
        if tsi is not None and 'lc' in s:
            ph = compare_photometry(tsi, t, s['lc'][keep])
            out.update({'%s_rms' % name: ph['rms'], '%s_mad' % name: ph['mad'], '%s_n' % name: int(ph['n']),
                        '%s_obs_rms' % name: ph['rms_obs']})
    out = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}
    if save:
        with open(os.path.join(folder, 'stats.json'), 'w') as f:
            json.dump(out, f, indent=1)
    return out


def load_sweep_stats(base):
    """Table (pandas DataFrame) of the stats.json of every set under base (base/*/stats.json, or base/sets/*/...)."""
    import glob
    import json
    import os
    import pandas as pd
    files = sorted(glob.glob(os.path.join(str(base), '*', 'stats.json')) +
                   glob.glob(os.path.join(str(base), 'sets', '*', 'stats.json')))
    if not files:
        raise FileNotFoundError('no stats.json under %s' % base)
    rows = []
    for f in files:
        d = json.load(open(f))
        d['folder'] = os.path.basename(os.path.dirname(f))
        rows.append(d)
    return pd.DataFrame(rows)


def best_sets(df, value='rv_rms', n=5):
    """The n sets with the smallest value (a column of load_sweep_stats)."""
    return df.dropna(subset=[value]).sort_values(value).head(n)


def _draw_outline(ax, mask, **kw):
    """Outline of the True cells of a 2D mask (imshow cells centred on integers)."""
    ny, nx = mask.shape
    for y in range(ny):
        for x in range(nx):
            if not mask[y, x]:
                continue
            if x == 0 or not mask[y, x - 1]:
                ax.plot([x - 0.5, x - 0.5], [y - 0.5, y + 0.5], **kw)
            if x == nx - 1 or not mask[y, x + 1]:
                ax.plot([x + 0.5, x + 0.5], [y - 0.5, y + 0.5], **kw)
            if y == 0 or not mask[y - 1, x]:
                ax.plot([x - 0.5, x + 0.5], [y - 0.5, y - 0.5], **kw)
            if y == ny - 1 or not mask[y + 1, x]:
                ax.plot([x - 0.5, x + 0.5], [y + 0.5, y + 0.5], **kw)


def plot_sweep_heatmaps(df, value='rv_rms', x='A_th', y='I_th', panel='T_sp', fixed=None, levels=None, title=None,
                        unit=None, cmap=None, save=None):
    """One heatmap of value (y against x) per value of panel, as the figures of the optimisation of the thresholds;
    the other parameters (fixed: {name: value}; otherwise the minimum over them) are reduced by the minimum.
    levels : values whose regions (value < level) are outlined in red (solid, dashed, dotted from the smallest).
    Returns fig, axes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    d = df.copy()
    for k, v in (fixed or {}).items():
        d = d[np.isclose(d[k], v)]
    if cmap is None:
        try:
            import cmasher as cmr
            cmap = cmr.get_sub_cmap(cmr.torch, 0, 0.95)
        except ImportError:
            cmap = 'inferno'
    panels = sorted(d[panel].unique()) if panel else [None]
    xs, ys = sorted(d[x].unique()), sorted(d[y].unique())
    vmin, vmax = d[value].min(), d[value].max()
    fig, axes = plt.subplots(1, len(panels), figsize=(max(4.5 * len(panels), 6), 4.5), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw={'wspace': 0.05})
    axes = axes[0]
    styles = [('-', 3), ('--', 2.5), (':', 2.5)]
    for ax, p in zip(axes, panels):
        sub = d if p is None else d[d[panel] == p]
        grid = sub.groupby([y, x])[value].min().unstack(x).reindex(index=ys, columns=xs).values
        im = ax.imshow(grid, origin='lower', aspect='auto', vmin=vmin, vmax=vmax, cmap=cmap, alpha=0.95)
        for lev, (ls, lw) in zip(sorted(levels or [])[:3], styles):
            _draw_outline(ax, np.nan_to_num(grid, nan=np.inf) < lev, color='red', linestyle=ls, linewidth=lw)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(['%g' % v for v in xs], rotation=45)
        ax.set_yticks(range(len(ys)))
        ax.set_yticklabels(['%g' % v for v in ys])
        ax.set_xlabel(PARAM_LABELS.get(x, x))
        if p is not None:
            ax.set_title('%s = %g' % (PARAM_LABELS.get(panel, panel), p))
    axes[0].set_ylabel(PARAM_LABELS.get(y, y))
    cbar = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.01)
    cbar.set_label('RMS%s' % (' [%s]' % unit if unit else ''))
    if levels:
        axes[-1].legend(handles=[Line2D([0], [0], color='red', linestyle=ls, lw=lw, label='< %g%s' % (lev, ' ' + unit if unit else ''))
                                 for lev, (ls, lw) in zip(sorted(levels)[:3], styles)], fontsize=8)
    if title:
        fig.suptitle(title, y=1.02)
    if save:
        fig.savefig(save, bbox_inches='tight')
    return fig, axes


def plot_sweep_parameters(df, value='rv_rms', parameters=('T_sp', 'noise_th', 'I_th', 'A_th', 'B_sat'), unit=None,
                          save=None):
    """value against every parameter (all the sets, one point each) with the minimum as a dashed line."""
    import matplotlib.pyplot as plt
    parameters = [p for p in parameters if p in df and df[p].nunique() > 0]
    n = len(parameters)
    cols = 2 if n > 1 else 1
    fig, axes = plt.subplots((n + 1) // cols, cols, figsize=(6.5 * cols, 4.5 * ((n + 1) // cols)), squeeze=False)
    axes = axes.ravel()
    for ax, p in zip(axes, parameters):
        ax.plot(df[p], df[value], 'o', alpha=0.35, markersize=3)
        ax.axhline(df[value].min(), ls='--', alpha=0.7)
        ax.set_xlabel(PARAM_LABELS.get(p, p))
        ax.set_ylabel('%s%s' % (value, ' [%s]' % unit if unit else ''))
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches='tight')
    return fig, axes


def _main(argv=None):
    """python -m sunsim.observations stats|collect ...  (see --help)"""
    import argparse
    import os
    p = argparse.ArgumentParser(prog='python -m sunsim.observations', description=(
        'stats: MAD and RMS of a simulated set (folder of sunsim-sdo-maps --conf) against HARPS-N, SORCE, TSIS-1 '
        '(stats.json); collect: table of all the sets (sweep_stats.csv) and the figures of the sweep'))
    sub = p.add_subparsers(dest='what', required=True)
    s = sub.add_parser('stats')
    s.add_argument('folder')
    s.add_argument('--start', required=True, help='date of t = 0 of the simulation (the --start of sunsim-sdo-maps)')
    s.add_argument('--harpsn'), s.add_argument('--sorce'), s.add_argument('--tsis')
    s.add_argument('--interventions', help='HARPS-N interventions (one offset per instrumental period)')
    s.add_argument('--window', nargs=2, default=None, help='first and last dates of the epochs compared')
    s.add_argument('--param', nargs='*', default=[], help='key=value saved with the statistics (e.g. T_sp=300)')
    c = sub.add_parser('collect')
    c.add_argument('base', help='folder of the sets')
    c.add_argument('--out', default=None, help='folder of the table and the figures (default base)')
    c.add_argument('--rv-levels', type=float, nargs='*', default=[0.85, 0.90, 0.95])
    c.add_argument('--tsi-levels', type=float, nargs='*', default=[130, 150, 200])
    a = p.parse_args(argv)
    if a.what == 'stats':
        end = None
        harps = load_harpsn(a.harpsn, a.start, end=end) if a.harpsn else None
        sorce = load_sorce(a.sorce, a.start) if a.sorce else None
        tsis = load_tsis(a.tsis, a.start) if a.tsis else None
        cuts = load_interventions(a.interventions, a.start) if a.interventions else None
        params = {}
        for kv in a.param:
            k, v = kv.split('=', 1)
            try:
                v = float(v)
            except ValueError:
                pass
            params[k] = v
        r = sweep_stats(a.folder, a.start, harps, sorce, tsis, cuts, window=a.window, params=params)
        print(' '.join('%s=%.4g' % (k, v) if isinstance(v, float) else '%s=%s' % (k, v) for k, v in r.items()))
        return 0
    import matplotlib
    matplotlib.use('Agg')
    out = a.out or a.base
    os.makedirs(out, exist_ok=True)
    df = load_sweep_stats(a.base)
    df.to_csv(os.path.join(out, 'sweep_stats.csv'), index=False)
    print('%d sets -> %s' % (len(df), os.path.join(out, 'sweep_stats.csv')))
    # facular threshold of the heatmaps: A_th (area), or B_sat for a sweep of facular fractions (faculae='fraction')
    fac = 'B_sat' if 'B_sat' in df and ('A_th' not in df or df['A_th'].isna().all()) else 'A_th'
    for value, unit, levels, title in (('rv_rms', r'm$\,$s$^{-1}$', a.rv_levels, 'RV - HARPS-N'),
                                       ('sorce_rms', 'ppm', a.tsi_levels, 'TSI - SORCE/TIM'),
                                       ('tsis_rms', 'ppm', a.tsi_levels, 'TSI - TSIS-1/TIM')):
        if value not in df or df[value].isna().all():
            continue
        print('best %s: %s' % (value, best_sets(df, value, 1).iloc[0].to_dict()))
        for noise in sorted(df['noise_th'].unique()) if 'noise_th' in df else [None]:
            fixed = {} if noise is None else {'noise_th': noise}
            tag = '' if noise is None else '_noise%g' % noise
            plot_sweep_heatmaps(df, value, fac, 'I_th', 'T_sp', fixed=fixed, levels=levels, unit=unit, title=title,
                                save=os.path.join(out, '%s_I_%s%s.pdf' % (value, 'A' if fac == 'A_th' else 'Bsat', tag)))
            plot_sweep_heatmaps(df, value, 'T_sp', 'I_th', fac, fixed=fixed, unit=unit, title=title,
                                save=os.path.join(out, '%s_I_T%s.pdf' % (value, tag)))
        plot_sweep_parameters(df, value, unit=unit, save=os.path.join(out, '%s_parameters.pdf' % value))
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(_main())
