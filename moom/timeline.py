"""Time conversion and deterministic boundary constraints."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
from scipy.ndimage import gaussian_filter1d

def sample_times(n, fps):
    if not np.isfinite(fps) or not 1 <= fps <= 1000 or n < 1:
        raise ValueError("Expected a finite positive frame rate and nonempty sequence")
    return np.minimum(np.arange(max(1, round(n*30/fps)))*fps/30, n-1)

def resample(x, grid, fps, rot=False):
    a = np.asarray(x, float)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite motion samples")
    if fps == 30:
        return a.astype('f')
    if len(a) == 1:
        return np.repeat(a, len(grid), axis=0).astype('f')
    if rot:
        out = []
        for j in range(0, a.shape[1], 3):
            r = Rotation.from_rotvec(a[:, j:j+3])
            if fps > 30:
                q = r.as_quat()
                q[1:] *= np.cumprod(np.where((q[:-1]*q[1:]).sum(1)<0, -1., 1.))[:,None]
                r = Rotation.from_quat(gaussian_filter1d(q, .38*fps/30, axis=0, mode='nearest'))
            out.append(Slerp(np.arange(len(a)), r)(grid).as_rotvec())
        return np.concatenate(out, 1).astype('f')
    if fps > 30:
        a = gaussian_filter1d(a, .38*fps/30, axis=0, mode='nearest')
    return PchipInterpolator(np.arange(len(a)), a)(grid).astype('f')

def check_world(pos, quat):
    if len(pos)<2:
        raise ValueError("A video track needs at least two observations. Use a keyframe for a single pose.")
    norm = np.linalg.norm(quat, axis=1)
    if not np.isfinite(np.c_[pos,quat]).all() or (norm < 1e-6).any():
        raise ValueError("Invalid world position or wxyz quaternion")
    q = quat/norm[:, None]
    distance = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    angle = 2*np.arccos(np.clip(abs((q[1:]*q[:-1]).sum(1)), 0, 1))
    bad = np.flatnonzero((distance>.25) | (angle>1.15))
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"World track discontinuity at frames {i} to {i+1} "
                         f"({distance[i]:.3f} m, {angle[i]:.2f} rad). Check metres, time, camera "
                         "and identity. Split the video at cuts or re-estimate the camera.")

def constrain(x, target, idx, p, decode, hard=False):
    """Correct soft targets continuously, leaving horizontal increments and prefix untouched."""
    y = x.copy()
    meta = {}
    if len(idx):
        residual = target[idx, 258]-x[idx, 258]
        knots, vals = list(idx), list(np.clip(residual, -.12, .12))
        if p and idx[0]>p:
            knots.insert(0, p-1)
            vals.insert(0, 0.)
        elif idx[0] > 12:
            knots.insert(0, idx[0]-12)
            vals.insert(0, 0.)
        if idx[-1]<len(x)-13:
            knots.append(idx[-1]+12)
            vals.append(0.)
        grid = np.clip(np.arange(p,len(x)),knots[0],knots[-1])
        dz = PchipInterpolator(knots, vals)(grid) if len(knots)>1 else vals[0]
        # Tiny changes to a good pose can destabilise a different morphology.
        if hard or np.max(abs(residual)) * 1.32284549 > .02:
            y[p:,258] += dz
        if hard:
            for i in idx:
                path = np.minimum(1.,abs(np.arange(len(x))-i)/6)
                other = idx[idx!=i]
                if len(other):
                    path[np.min(abs(np.arange(len(x))[:,None]-other),axis=1)==0] = 1
                mix = 1-path**2*(3-2*path)
                mix[:p] = 0
                for col in (slice(0,256),slice(260,266)):
                    y[:,col] += mix[:,None]*(target[i,col]-y[i,col])
                y[i,258] = target[i,258]
        meta['anchor_error_before_m'] = float(np.max(abs(residual))*1.32284549)
        meta['anchor_error_after_m'] = float(np.max(abs(y[idx,258]-target[idx,258]))*1.32284549)
    if p>=3:
        q = decode(y)['dof']
        before = float(abs(q[p]-q[p-1]).max())
        hard_gap = int(idx[0]-p) if len(idx) else 12
        # A soft first pose on the splice itself can blend with the last observed
        # velocity. Never move an explicit hard anchor or an observed frame.
        next_gap = int(idx[1]-p) if len(idx)>1 else 12
        duration = min(12, len(x)-p, hard_gap if hard or hard_gap>=3 else next_gap)
        if len(idx) and hard_gap<3 and not hard and before>.15:
            meta['transition_warning'] = "Early soft target blended. Leave 12 to 18 frames for higher pose accuracy."
        meta.update(seam_before_rad=before, transition_frames=duration)
        if before > .15 and duration >= 3:
            j = np.arange(duration)
            t = j/duration
            w = (1-t)**2*(1+2*t)
            for col in (slice(0,256),slice(258,259),slice(260,266)):
                slope = .5*(x[p-1,col]-x[p-3,col])
                extrap = x[p-1,col] + np.minimum(j+1,2)[:,None]*slope
                block = y[p:p+duration,col]
                block += (extrap-block)*(.84*w[:,None])
        elif before > .15:
            meta['transition_warning'] = "First anchor is too close. Allow 12 to 18 transition frames."
        meta['seam_after_rad'] = float(abs(decode(y)['dof'][p]-q[p-1]).max())
        if meta['seam_after_rad'] > .15:
            meta['transition_warning'] = "Abrupt joint change. Allow 12 to 18 transition frames."
    return y, meta
