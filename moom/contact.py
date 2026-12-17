"""Per-robot support constraints. Geometry and corrections are expressed in metres."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation as R
from .codec import LAYOUT

BODIES = json.loads(Path(__file__).with_name('kinematics.json').read_text())
NORM = np.linalg.norm


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode='nearest')


@lru_cache(None)
def structure(name):
    legs = BODIES[name]['feet']
    a, b = (set(f['joints']) for f in legs)
    active = a ^ b  # Shared waist motion must never be solved twice.
    nodes = []
    for par, pos, mat, idx, axis in BODIES[name]['nodes']:
        ax = np.array(axis)
        nodes.append((par, np.array(pos), np.array(mat), idx, ax / max(NORM(ax), 1e-9)))
    return nodes, [(f['link'], [j for j in f['joints'] if j in active],
                    np.asarray(f['samples'])) for f in legs]


def fk(track, name, full=False, jac=False):
    """World link origins, lowest collision samples, centre sites and optional Jacobians."""
    p = track['root_trans'].astype(float)
    r = R.from_quat(track['root_rot_quat'][:, [1, 2, 3, 0]]).as_matrix()
    q = track['dof']
    nodes, feet = structure(name)
    pos, rot, axes, pivots = [p], [r], {}, {}
    stop = len(nodes) if full else max(f[0] for f in feet) + 1
    for par, d, rest, j, ax in nodes[1:stop]:
        t = pos[par] + rot[par] @ d
        m = rot[par] @ rest
        if j >= 0:
            if jac:
                axes[j], pivots[j] = m @ ax, t
            m = m @ R.from_rotvec(q[:, j, None] * ax).as_matrix()
        pos.append(t)
        rot.append(m)
    if full:
        return np.stack(pos, axis=1)
    sites, heights, derivs = [], [], []
    for link, ids, samples in feet:
        m, t = rot[link], pos[link]
        # Use bounded blocks for dense soles on long recordings.
        h = np.concatenate([(z @ samples.T).min(1) for z in np.array_split(
            m[:, 2], max(1, (len(m)+2047)//2048))]) + t[:, 2]
        local = np.array([(samples[:, 0].min()+samples[:, 0].max())/2,
                          np.median(samples[:, 1]), samples[:, 2].min()])
        site = t + m @ local
        if jac:
            J = np.stack([np.cross(axes[j], site - pivots[j]) for j in ids], axis=2)
            derivs.append((J, ids))
        sites.append(site)
        heights.append(h)
    return np.stack(sites, 1), np.stack(heights, 1), derivs


def spans(mask, minimum=3):
    for i, j in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
        if j-i >= minimum:
            yield int(i), int(j)


def evidence(sites, h, human, height):
    """Return paired support masks and local target heights. Preserve steps and flight."""
    if human is None:
        speed = NORM(np.gradient(smooth(sites, 1), axis=0), axis=-1)
        low = h.min(1)
        base = np.quantile(low, .32)
        local = median_filter(low, size=13, mode='nearest')
        mask = (speed < .008) & (h < local[:, None]+.024) & (h < base+.055)
        return mask, np.zeros_like(h), base
    pts = human * height
    speed = NORM(np.gradient(smooth(pts, 1), axis=0), axis=-1)
    floor = pts[..., 2].min(-1)
    typical = np.quantile(floor.min(1), [.05, .95])
    grounded = typical[1] - typical[0] < .055
    target = np.zeros_like(h) if grounded else floor.copy()
    mask = (speed.max(-1) < .0055)
    if grounded:
        mask &= floor < .048
    else:
        # Reject a stationary swing foot far above the other foot.
        mask &= floor < floor.min(1)[:, None] + .29 * height
    return mask, target, 0.


def _solve(J, delta):
    # Damped least squares on a three-dimensional foot-centre constraint.
    m = J @ J.transpose(0, 2, 1) + .052**2*np.eye(3)
    return (J.transpose(0, 2, 1) @ np.linalg.solve(m, delta[..., None]))[..., 0]


def refine(track, name, *, human=None, prefix=0, anchors=(), kind='free', protect=False, observed=False):
    spec = LAYOUT[name]
    n = len(track['dof'])
    report = {'status': 'insufficient evidence', 'support_frames': 0, 'accepted': 0,
              'rejected': 0, 'max_dz_m': 0., 'max_dq_rad': 0.}
    if n < 6 or prefix >= n-3:
        return track, report
    sites, h, chains = fk(track, name, jac=True)
    hmin = h.min(1)
    mask, ref, baseline = evidence(sites, h, human, spec['height'])
    report.update(initial_floor_m=float(hmin[0]), min_floor_m=float(hmin.min()),
                  max_floor_m=float(hmin.max()), support_frames=int(mask.sum()))
    # The absolute video origin can be arbitrary. Keep the original offset reconstructible.
    moving_z = np.ptp(smooth(hmin, 5)) > .145
    root = track['root_trans']
    envelope = np.ones(n)
    if prefix:
        envelope = np.clip((np.arange(n)-prefix+1)/12, 0, 1)
        envelope = envelope**2 * (3 - 2*envelope)
    if human is None:
        if observed:
            constant = -float(baseline)
        elif mask.sum() >= 4 and not moving_z and kind != 'jacks':
            constant = float(np.clip(-np.median(h[mask]), -.080, .080))
        else:
            constant = 0.
        dz = np.full(n, constant)
        if moving_z or kind == 'jacks':
            mask[:] = False
    else:
        # Estimate residuals only on supported feet. No global clamp of local terrain Z.
        w = mask.sum(1)
        dz = smooth(((ref-h)*mask).sum(1), 4) / (.16 + smooth(w.astype(float), 4))
        dz = np.clip(dz, -.038, .038)
    if human is None and not observed and kind=='walk' and not prefix and not len(anchors):
        # Explicit level walking with a gradually displaced floor. Only the slow
        # baseline is removed, preserving step timing and the swing foot.
        bias = smooth(hmin, 3.)
        if (moving_z and bias[0]>.12 and abs(bias[-1])<.08 and
                np.max(abs(np.diff(bias)))<.018 and np.quantile(abs(hmin-bias),.95)<.035):
            dz = np.clip(-bias, -.38, .09)
            report['walk_baseline'] = True
    if human is None and not observed and root[0,2] < .70*spec['root']:
        report['status'] = 'unchanged: deep initial pose'
        return track, report
    # Leave small support compression in place on apparently level motion.
    if human is None and not observed and not moving_z:
        dz *= .72
    if protect:
        for i in anchors:
            envelope = np.minimum(envelope, np.minimum(1.,abs(np.arange(n)-i)/5))
    dz *= envelope
    if human is None and not observed:
        # Only apply a height calibration if the support and penetration tests agree.
        old, new = hmin, hmin+dz
        if (np.median(abs(new)) > np.median(abs(old))+.0001 or
                np.mean(new < -.012) > np.mean(old < -.012)+.05 or
                np.mean(new > .028) > np.mean(old > .028)+.05):
            dz[:] = 0.
    p = root.copy()
    p[:, 2] += dz
    q = track['dof'].copy()
    penalty = envelope.copy()
    penalty[:prefix] = 0
    for i in anchors:
        penalty = np.minimum(penalty, np.minimum(1., abs(np.arange(n)-i)/5))
    for side, (jac, ids) in enumerate(chains):
        for start, stop in spans(mask[:, side], 4):
            if stop <= prefix or stop-start < 5:
                continue
            sl = slice(start, stop)
            a = sites[sl, side]
            ground = h[sl, side]+dz[sl]
            xy = a[:, :2]
            drift = np.median(xy, axis=0) - xy
            # Do not pull a moving or rolling foot to a single point over long spans.
            drift = np.clip(drift, -.022, .022)
            if np.ptp(xy, axis=0).max() > .080:
                drift = smooth(xy, 6)-xy
            dh = ref[sl, side] - ground
            err = np.c_[drift, np.clip(dh, -.013, .013)]
            amp = NORM(err, axis=1)
            if amp.max() < .001:
                continue
            err *= np.minimum(1., .021/np.maximum(amp, 1e-8))[:, None]
            # Smooth residuals only. Preserve genuine changes of the original leg angles.
            buf = np.zeros((stop-start+14, len(ids)))
            buf[7:-7] = np.clip(_solve(jac[sl], err), -.075, .075)
            residual = smooth(buf, 1.85)
            left, right = max(0, start-7), min(n, stop+7)
            d = residual[7-start+left:7+right-start] * penalty[left:right, None]
            if start == 0 and not protect:
                d[:1] = d[1]
            q[left:right, ids] += d
    lo, hi = np.asarray(spec['lower']), np.asarray(spec['upper'])
    q = np.clip(q, lo, hi).astype('f')
    q[:prefix] = track['dof'][:prefix]
    out = dict(track, root_trans=p, dof=q)
    # Evaluate the actual constrained result. Discard harmful changes, leg by leg.
    after, h2, _ = fk(out, name)
    for side, (_, ids) in enumerate(chains):
        a = track['dof'][:, ids]
        b = q[:, ids]
        ok = mask[:-1, side] & mask[1:, side]
        if not np.any(a != b):
            continue
        def slip(x):
            return NORM(np.diff(x[:, side, :2], axis=0), axis=1)[ok].mean()
        def jerk(x):
            return abs(np.diff(x, 3, axis=0)).mean()
        zmask = mask[:, side]
        old_z = abs((h[:, side]-ref[:, side])[zmask]).mean()
        new_z = abs((h2[:, side]-ref[:, side])[zmask]).mean()
        if (not ok.any() or slip(after) > slip(sites)+.00002 or new_z > old_z+.001 or
                jerk(b) > 1.045*jerk(a)+.000035 or
                (h2[:, side]-h[:, side]-dz).min() < -.017):
            q[:, ids] = a
            report['rejected'] += 1
        else:
            report['accepted'] += 1
    if human is not None and mask.any():
        _, end, _ = fk(out, name)
        if abs((end-ref)[mask]).mean() > abs((h-ref)[mask]).mean()+.0001:
            report['status'] = 'reverted: vertical residual'
            return track, report
    report.update(status='contact' if report['accepted'] else
                  'height' if np.any(dz) else 'unchanged',
                  max_dz_m=float(abs(dz).max()), max_dq_rad=float(abs(q-track['dof']).max()),
                  coordinate_offset_m=float(dz[0]) if observed and human is None else 0.)
    return out, report
