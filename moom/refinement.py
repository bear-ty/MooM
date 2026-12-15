import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from .markers import yaw, markers as fk, floor


def recommend(kind):
    return dict(jacks=120, walk=135, wave=96, throw=90).get(kind, 120)


def extrema(xyz, kind, offset=0):
    if kind == "jacks":
        z = np.mean(xyz[:, [13, 17], 2] - xyz[:, [10, 14], 2], -1)
        return offset + find_peaks(z[offset:], distance=10, prominence=0.24)[0]
    if kind == "walk":
        # Peaks of ankle separation repeat every step.
        z = np.linalg.norm(xyz[:, 3, :2] - xyz[:, 7, :2], axis=-1)
        return offset + find_peaks(z[offset:], distance=8, prominence=0.105)[0]
    return np.array([], int)


def rhythm_map(n, peaks, kind):
    # Variable speed only for a clearly periodic prompt with sufficient measured cycles.
    x = np.arange(n, dtype=float)
    if len(peaks) < 3:
        return x
    gaps = np.diff(peaks)
    lo, hi = (17, 65) if kind == "jacks" else (9, 29)
    if np.any((gaps < lo) | (gaps > hi)) or np.std(gaps) / np.mean(gaps) < 0.055:
        return x
    target = np.linspace(peaks[0], peaks[-1], len(peaks))
    for mix in (0.8, 0.6, 0.4, 0.2, 0.1):
        t = peaks + mix * np.clip(target - peaks, -8, 8)
        xp = np.r_[0, t, n - 1]
        f = PchipInterpolator(xp, np.r_[0, peaks, n - 1])(x)
        correction = gaussian_filter1d(f - x, 2.0, mode="nearest")
        correction *= np.minimum(1, np.minimum(x, n - 1 - x) / 6)
        if abs(np.diff(correction)).max() <= 0.25:
            return x + correction
    return x


def warp(f, grid):
    # Resample absolute XY and heading, then restore the incoming relative increments.
    if np.array_equal(grid, np.arange(len(f))):
        return f.copy()
    assert grid[0] == 0 and grid[-1] == len(f) - 1 and np.all(np.diff(grid) > 0)
    x = f.astype(float).copy()
    r = x[:, 256:]
    yaw = np.cumsum(np.r_[0.0, r[1:, 3]])
    xy = np.cumsum(np.r_[0j, (r[1:, 0] + 1j * r[1:, 1]) * np.exp(1j * yaw[1:]) / 30])
    r[:, 0] = xy.real
    r[:, 1] = xy.imag
    r[:, 3] = yaw
    y = CubicSpline(np.arange(len(x)), x, axis=0)(grid)
    heading = y[:, 259].copy()
    vel = 30 * np.diff(y[:, 256] + 1j * y[:, 257]) * np.exp(-1j * heading[1:])
    y[1:, 256] = vel.real
    y[1:, 257] = vel.imag
    y[1:, 259] = np.diff(heading)
    y[0] = f[0]
    return y.astype(f.dtype)


def soften(x, idx, prefix=0, strength=4.0, radius=6):
    """Keep the incoming context, all decoded anchors and the global integrated route fixed."""
    idx = np.asarray(idx, dtype=int)
    if idx.size and (np.any(idx < 0) or np.any(idx >= len(x)) or np.any(np.diff(idx) <= 0)):
        raise ValueError("Bad anchor indices")
    if not 0 <= prefix < len(x):
        raise ValueError("Invalid prefix length")
    free = np.zeros(len(x), bool)
    for i in idx:
        if 1 < i < len(x) - 2:
            free[max(0, i - radius) : i + radius + 1] = True
    if prefix:
        free[prefix : prefix + 8] = True
    free[idx] = False
    free[: max(prefix, 2)] = False
    free[-2:] = False
    if not free.any():
        return x.copy()
    select = np.r_[:256, 258, 260:266]
    raw = x.astype(float)[:, select]
    d = np.diff(
        (np.arange(len(x))[:, None] == np.flatnonzero(free)[None, :]).astype(float), n=3, axis=0
    )
    delta = np.linalg.solve(
        np.eye(d.shape[1]) + strength * d.T @ d, -strength * d.T @ np.diff(raw, n=3, axis=0)
    )
    cand = x.copy()
    # Per-frame translation limit in normalized height. Avoid changing XY and yaw increments.
    delta[:, 256] = np.clip(delta[:, 256], -0.012, 0.012)
    cand[np.ix_(free, select)] = raw[free] + delta
    assert np.array_equal(cand[idx], x[idx]) and np.array_equal(cand[:prefix], x[:prefix])
    return cand


def finish(raw, observed, idx, prefix, kind, decode):
    x = raw.copy()
    if prefix:
        x[:prefix] = observed[:prefix]
    x[0, [256, 257, 259]] = 0
    a = decode(x)
    xyz = fk(a)
    meta = {"timing": False, "blend": 0.0, "prefix": prefix}
    if not prefix and not len(idx) and kind in ("jacks", "walk"):
        p = extrema(xyz, kind)
        grid = rhythm_map(len(x), p, kind)
        y = warp(x, grid)
        if np.array_equal(x, y):
            return x, meta
        b = decode(y)
        p1 = extrema(fk(b), kind)
        if (
            len(p1) == len(p)
            and np.std(np.diff(p1)) < np.std(np.diff(p))
            and floor(b).min() >= floor(a).min() - 0.004
        ):
            meta.update(
                timing=True, max_shift_frames=float(abs(grid - np.arange(len(x))).max())
            )
            return y, meta
    if not (prefix or len(idx)):
        return x, meta
    z = soften(x, idx, prefix)
    fa = floor(a)
    for gain in [1.0, 0.65, 0.35, 0.15]:
        y = x + (z - x) * gain
        b = decode(y)
        change = abs(a["dof"] - b["dof"]).max()
        if change > 0.18:
            continue
        fb = floor(b)
        if min(fb - fa) < -0.009 or min(fb) < min(fa) - 0.004:
            continue
        if len(idx):
            for key in ["root_rot_quat", "root_trans", "dof"]:
                if np.max(abs(a[key][idx] - b[key][idx])) >= 2e-5:
                    raise RuntimeError("Anchor moved during smoothing")
        meta.update(blend=gain, delta_rad=float(change))
        return y, meta
    return x, meta


def active_crop(raw, n, decode):
    # Select an active interval within one draw, without replacing steps or looping.
    x = decode(raw)
    y = yaw(x)
    xyz = fk(x)
    xy = x["root_trans"][:, :2]
    rel = xyz[:, [3, 7], :] - xyz[:, 0:1]
    v = np.linalg.norm(np.diff(rel, axis=0), axis=-1).mean(1) * 30

    def quality(i):
        z = v[i : i + n - 1]
        speed = np.linalg.norm(np.diff(xy[i : i + n], axis=0), axis=1) * 30
        return (
            np.mean(np.minimum(speed, 0.8))
            + 0.35 * np.mean(np.minimum(z, 0.65))
            - 0.7 * np.mean(speed < 0.22)
            - 0.006 * np.ptp(y[i : i + n])
        )

    start = max(range(0, len(raw) - n + 1, 2), key=quality)
    return start
