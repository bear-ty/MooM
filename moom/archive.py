"""Preserve post-decoder offsets and exact exported history across continuations."""
import json
import numpy as np
from .geometry import decode
from .codec import LAYOUT

def restore(path, tracks, shared, n):
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f['shared'][:n],shared[:n]):
            raise ValueError("Prefix and corrections are from different motions")
        for k,t in tracks.items():
            if k+'_dof' not in f:
                continue
            for key in ['dof','root_trans','root_rot_quat']:
                a = f[k+'_'+key][:n]
                if a.shape!=t[key][:n].shape or not np.isfinite(a).all():
                    raise ValueError(f"Bad archived prefix {k} {key}")
                if key=='dof' and ((a<np.asarray(LAYOUT[k]['lower'])-1e-6).any() or
                                   (a>np.asarray(LAYOUT[k]['upper'])+1e-6).any()):
                    raise ValueError("Prefix joint limits violated")
                if key=='root_rot_quat' and not np.allclose(np.linalg.norm(a,axis=1),1.,atol=1e-5):
                    raise ValueError("Invalid prefix quaternion")
                # Keep the previous offsets and decay them on the new side of the join.
                if n<len(t[key]) and key!='root_rot_quat':
                    w = min(12,len(t[key])-n)
                    ramp = .5+.5*np.cos(np.linspace(0,np.pi,w))
                    t[key][n:n+w] += (a[-1]-t[key][n-1])*ramp[:,None]
                    if key=='dof':
                        t[key][n:n+w] = np.clip(t[key][n:n+w],LAYOUT[k]['lower'],LAYOUT[k]['upper'])
                t[key][:n] = a

def write(stage,model,shared,tracks,prompt):
    n = len(shared)
    np.savez_compressed(stage/'shared.npz', shared=shared, fps=30)
    packed = dict(shared=shared)
    info = model.info
    warnings = list(info.get('video',{}).get('flags',[]))
    for k,v in tracks.items():
        spec = LAYOUT[k]
        for key in ['dof','root_trans','root_rot_quat']:
            packed[k+'_'+key] = v[key]
        raw = decode(shared,model.codec,k)
        diff = abs(raw['dof']-np.clip(raw['dof'],spec['lower'],spec['upper']))
        a,b = np.unravel_index(np.argmax(diff),diff.shape)
        info['limits'][k].update(peak_frame=int(a),joint=spec['joints'][b])
        if diff.max()>.1:
            warnings.append(f"{spec['name']} limit correction {diff.max():.3f} rad at frame {a}, {spec['joints'][b]}")
        diag = info['contacts'][k]
        diag['peak_root_speed_mps'] = float(np.linalg.norm(np.diff(v['root_trans'],axis=0),axis=1).max(initial=0)*30)
        diag['peak_joint_step_rad'] = float(abs(np.diff(v['dof'],axis=0)).max(initial=0))
        err = diag.get('anchor_errors')
        if err and err['max_dof_rad'] > .35:
            warnings.append(f"{spec['name']} keyframe mismatch at {err['frame']}, {err['joint']}. Check spacing and limits.")
        if diag.get('initial_floor_m',0)>.10 and info.get('source')=='generation':
            warnings.append(f"{spec['name']} elevated start. Check support before tracking.")
        if v['root_trans'][0,2]<spec['root']*.70:
            warnings.append(f"{spec['name']} low initial root. Prepare the initial pose separately.")
        if info.get('prefix',0):
            i=info['prefix']
            diag['join_rad']=float(np.max(abs(np.diff(v['dof'][i-1:i+1],axis=0))))
            if diag['join_rad']>.18:
                warnings.append(f"{spec['name']} abrupt join at {i}. Leave more time before the first anchor.")
        np.savez_compressed(stage/(k+'.npz'),**v)
    if any(k.startswith('atlas') for k in tracks):
        warnings.append('Atlas is numeric only. Visualization remains unvalidated.')
    if info.get('zero_features'):
        warnings.append('Empty visual features. Interface check only.')
    if info.get('constraints',{}).get('transition_warning'):
        warnings.append(info['constraints']['transition_warning'])
    np.savez_compressed(stage/'corrections.npz',**packed)
    if hasattr(model,'video_arrays') and info['source']=='video':
        np.savez_compressed(stage/'camera.npz',**model.video_arrays)
    info.update(duration_seconds=n/30,preview_geometry='joint centres and sole probes, v1',frames=n,robots=list(tracks),fps=30,prompt=prompt,warnings=warnings)
    (stage/'motion.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n',encoding='utf-8')
