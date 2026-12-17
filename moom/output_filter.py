"""Conservative zero-phase output filter. Invoked after all leg and history edits."""
import numpy as np
from scipy.signal import savgol_filter
from .contact import fk
from .codec import LAYOUT

def _limited(x, window, amount, cap):
    n = min(window, (len(x)-1)//2*2+1)
    target = savgol_filter(x, n, 3, axis=0, mode='interp')
    return np.clip((target-x)*amount[:,None], -cap, cap)

def _aligned(q):
    sign = np.where(np.sum(q[:-1]*q[1:],axis=1)<0,-1.,1.)
    return q*np.cumprod(np.r_[1.,sign])[:,None]

def _d3(x):
    return float(np.mean(np.abs(np.diff(x,3,axis=0))))

def polish(track, name, info):
    n = len(track['dof'])
    p = info.get('prefix', 0)
    if n-p < 5:
        return track, {'status':'short'}
    spec = LAYOUT[name]
    v = track['root_trans']
    q = track['dof']
    quat = _aligned(track['root_rot_quat'].astype(float))
    t = np.arange(n)
    distance = np.minimum(t-p+1, n-1-t).astype(float)
    distance[0] = 0
    for anchor in info.get('anchors',[]):
        distance = np.minimum(distance,abs(t-anchor))
    w = .5-.5*np.cos(np.clip(distance/3.,0.,1.)*np.pi)
    # Short symmetric filters, only a fraction of the residual. No time-shift or resampling.
    dq = _limited(q.astype(float),7,.46*w,.028)
    dv = _limited(v.astype(float),7,.38*w,.004)
    dr = _limited(quat,7,.38*w,.006)
    sites,h,_ = fk(track,name)
    speed = np.linalg.norm(np.diff(sites[:,:,:2],axis=0),axis=-1)
    support = (speed < .009) & (h[:-1] <= h[:-1].min(1)[:,None]+.035)
    quality = {'d3_before':_d3(q)}
    # Very rapid swings are sensitive to changes in local timing and amplitude.
    fast = np.max(np.abs(np.diff(q,axis=0))) > np.pi/6
    quality['fast_motion'] = bool(fast)
    for gain in ([.4] if fast else [1., .4]):
        new = dict(track)
        new['dof'] = np.clip(q+dq*gain, spec['lower'],spec['upper']).astype('f')
        new['root_trans'] = (v+dv*gain).astype('f')
        u = quat + dr*gain
        u /= np.linalg.norm(u,axis=1,keepdims=True)
        new['root_rot_quat'] = u.astype('f')
        fixed = w==0
        for k in ('dof','root_trans','root_rot_quat'):
            new[k][fixed] = track[k][fixed]
        loc,z,_ = fk(new,name)
        diff = z.min(1)-h.min(1)
        slip = np.linalg.norm(np.diff(loc[:,:,:2],axis=0),axis=-1)
        penalty = float((slip-speed)[support].mean()) if support.any() else 0.
        after = _d3(new['dof'])
        if (np.abs(diff).max() <= .0035 and penalty <= .00015 and
                after<=quality['d3_before']*1.001+1.e-8):
            quality.update(status='filtered', gain=gain,d3_after=after,
                           max_floor_change_mm=float(np.max(abs(diff))*1000),
                           support_speed_change_mm=penalty*1000)
            return new,quality
    # A high-risk contact must retain its original geometry. A no-op is reversible.
    quality.update(status='kept',d3_after=quality['d3_before'],gain=0.)
    return track,quality
