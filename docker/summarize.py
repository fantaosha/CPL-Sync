"""Parse CPL-Sync/SE-Sync verbose logs, print a summary table, and print RESULT: PASS if every
CPL-Sync run certified global optimality ("Found global optimum!", i.e. lambda_min(S - Lambda) >= -tol)
with a small suboptimality bound F(x) - tr(Lambda) (relative < 1e-4, or absolute < 1e-6 for
zero-cost tree graphs such as kitti_08, which has odometry edges only)."""
import glob, os, re, sys

# Paper Table I (f*, SE-Sync RTR/total s, CPL-Sync RTR/total s); i7-8750H, single core.
# The paper's "total time" matches the solver's time *without* the min-eigenvalue verification.
PAPER = {'ais2klinik': (188.5, 2.60, 2.71, 1.01, 1.15), 'city10000': (638.6, 0.86, 1.17, 0.515, 0.538),
         'CSAIL': (31.70, 0.005, 0.014, 0.001, 0.005), 'M3500': (193.9, 0.152, 0.216, 0.074, 0.098),
         'M3500a': (1598, 0.16, 0.228, 0.08, 0.103), 'M3500b': (3676, 0.527, 0.59, 0.26, 0.28),
         'M3500c': (4574, 0.75, 0.82, 0.37, 0.40), 'manhattan': (6432, 0.044, 0.108, 0.019, 0.042),
         'intel': (52.36, 0.038, 0.061, 0.017, 0.026), 'kitti_00': (125.7, 0.076, 0.11, 0.027, 0.038),
         'kitti_02': (108.4, 0.053, 0.085, 0.018, 0.029), 'kitti_05': (276.5, 0.023, 0.032, 0.008, 0.015),
         'kitti_06': (35.33, 0.005, 0.013, 0.001, 0.004), 'kitti_07': (23.93, 0.006, 0.014, 0.002, 0.005),
         'kitti_09': (61.31, 0.018, 0.029, 0.006, 0.01)}

d = sys.argv[1]
num = r'([-+0-9.eE]+|nan|-nan|inf)'
def grab(pat, t, conv=float):
    m = re.findall(pat, t)  # last match (TNT also prints 'Total elapsed computation time')
    return conv(m[-1]) if m else None
rows = []
for f in sorted(glob.glob(os.path.join(d, '*.log')), key=lambda p: (os.path.basename(p).lower())):
    ds, alg = os.path.basename(f)[:-4].split('__')
    t = open(f, errors='replace').read()
    r = dict(ds=ds, alg=alg + '-Sync',
             fy=grab(r'Value of dual SDP solution F\(Y\): ' + num, t),
             trl=grab(r'Value of primal SDP solution tr\(Lambda\): ' + num, t),
             lmin=grab(r'Minimum eigenvalue of certificate matrix S - Lambda: ' + num, t),
             gap=grab(r'SDP duality gap: ' + num, t),
             fx=grab(r'Value of rounded pose estimates F\(x\): ' + num, t),
             sub=grab(r'Suboptimality bound F\(x\) - tr\(Lambda\) of recovered pose estimate: ' + num, t),
             time=grab(r'Total elapsed computation time: ' + num, t),
             time_noeig=grab(r'without second order optimiality condition check: ' + num, t),
             rtr=sum(float(x) for x in re.findall(r'Found first-order critical point with value F\(Y\) = \S+!  Elapsed computation time: ' + num, t)),
             levels=len(re.findall(r'RIEMANNIAN STAIRCASE \(level', t)),
             outer=len(re.findall(r'^Iter:\s*\d+', t, re.M)),
             inner=sum(int(x) for x in re.findall(r'inner iters:\s*(\d+)', t)),
             glob='Found global optimum!' in t)
    r['rel'] = abs(r['sub']) / abs(r['trl']) if None not in (r['sub'], r['trl']) and r['trl'] else None
    # trivially certified tree graphs (e.g. kitti_08: odometry only, f* = 0): absolute bound tiny
    r['ok'] = r['glob'] and r['sub'] is not None and (abs(r['sub']) < 1e-6 or (r['rel'] is not None and r['rel'] < 1e-4))
    rows.append(r)
fmt = lambda v, s: (s % v) if v is not None else '-'
hdr = ("%-11s %-9s %11s %11s %9s %9s %9s %4s %12s %7s %8s %7s %9s %9s cert"
       % ('dataset', 'alg', 'F(x)=f*', 'paper f*', 'SDP gap', 'rel.sub', 'lam_min', 'lvl', 'iters(inner)',
          'RTR[s]', 'noeig[s]', 'tot[s]', 'pRTR[s]', 'pTot[s]'))
print('\n' + hdr); print('-' * len(hdr))
for r in rows:
    p = PAPER.get(r['ds']); k = 1 if r['alg'] == 'SE-Sync' else 3
    print("%-11s %-9s %11s %11s %9s %9s %9s %4d %12s %7.3f %8s %7s %9s %9s %s" % (
        r['ds'], r['alg'], fmt(r['fx'], '%.4e'), fmt(p and p[0], '%.4e'), fmt(r['gap'], '%.1e'),
        fmt(r['rel'], '%.0e'), fmt(r['lmin'], '%.1e'), r['levels'], '%d (%d)' % (r['outer'], r['inner']),
        r['rtr'], fmt(r['time_noeig'], '%.3f'), fmt(r['time'], '%.3f'),
        fmt(p and p[k], '%.3f'), fmt(p and p[k + 1], '%.3f'), r['ok']))
cpl = [r for r in rows if r['alg'] == 'CPL-Sync']
nok = sum(r['ok'] for r in cpl)
se = {r['ds']: r for r in rows if r['alg'] == 'SE-Sync'}
both = [(r, se[r['ds']]) for r in cpl if r['ds'] in se and r['fx'] and se[r['ds']]['fx'] and abs(se[r['ds']]['fx']) > 1e-6]
if both:
    print("\n[demo] CPL vs SE: max rel. diff of F(x) = %.1e" % max(abs(a['fx'] - b['fx']) / abs(b['fx']) for a, b in both))
    def avg(key):
        v = [b[key] / a[key] for a, b in both if a[key] and b[key]]
        return sum(v) / len(v) if v else float('nan')
    print("[demo] mean speedup SE/CPL: RTR %.2fx, time w/o eig-check %.2fx, total incl. eig-check %.2fx (paper: RTR 2.78x, total 2.51x)"
          % (avg('rtr'), avg('time_noeig'), avg('time')))
    fs = [(r['ds'], abs(r['fx'] - PAPER[r['ds']][0]) / PAPER[r['ds']][0]) for r in cpl if r['ds'] in PAPER and r['fx']]
    if fs:
        n, dmax = max(fs, key=lambda x: x[1])
        print("[demo] CPL-Sync f* vs paper Table I (%d datasets): max rel. diff %.1e (%s)" % (len(fs), dmax, n))
print("[demo] %d/%d CPL-Sync runs certified globally optimal (min-eig check passed, rel. bound < 1e-4 or abs. bound < 1e-6)" % (nok, len(cpl)))
print('[demo] RESULT: ' + ('PASS' if cpl and nok == len(cpl) else 'FAIL'))
