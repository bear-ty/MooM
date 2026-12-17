"""Public numeric input formats. No unpickling or guesses about axis conventions."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from .timeline import resample, sample_times

def read(path):
    if path.suffix.lower() != '.npz':
        raise ValueError(f"Expected an NPZ archive at {path}")
    with np.load(path, allow_pickle=False) as f:
        data = {key:f[key] for key in f.files}
    if 'fps' not in data and 'seconds' not in data:
        print(f'Warning: {path.name} has no fps. Assuming 30 Hz.',file=sys.stderr)
    return data

def pick(data, *names, required=True):
    keys = [k for k in names if k in data]
    if not keys:
        if required:
            raise ValueError('Missing field '+ ' or '.join(names))
        return None
    if any(not np.array_equal(data[k],data[keys[0]]) for k in keys[1:]):
        raise ValueError('Conflicting input keys '+', '.join(keys))
    a = data[keys[0]]
    if np.asarray(a).dtype.kind in 'fc' and not np.isfinite(a).all():
        raise ValueError(f"Non-finite values in {keys[0]}. Replace NaN and infinity before inference.")
    return a

def rate(data):
    hz = float(data.get('fps',30))
    if not np.isfinite(hz) or not 1<=hz<=1000:
        raise ValueError("fps must be a scalar between 1 and 1000")
    return hz

def body(data, model, sparse=False):
    pose = np.asarray(pick(data,'pose','poses'),dtype='f')
    if pose.ndim!=2 or pose.shape[1] not in (66,72) or not len(pose):
        raise ValueError("Expected SMPL axis-angle radians as pose [T,66] or [T,72]")
    beta = pick(data,'beta','betas')
    if beta.shape not in [(10,),(1,10),(len(pose),10)]:
        raise ValueError("Expected beta [10] or [T,10]")
    axis = str(data.get('up_axis','z')).lower().strip('+')
    if axis not in ('y','z'):
        raise ValueError('Set up_axis to Y or Z')
    trans = None
    if not sparse:
        trans = np.asarray(pick(data,'trans','transl'),dtype='f')
        if trans.shape!=(len(pose),3):
            raise ValueError('Expected trans [T,3]')
        unit = str(data.get('units','m')).lower()
        if unit not in ['m','mm','cm']:
            raise ValueError('Set units to m, mm or cm')
        trans = trans * {'m':1.,'cm':.01,'mm':.001}[unit]
    if axis=='y':
        rx = Rotation.from_euler('x',90,degrees=True)
        pose = pose.copy()
        pose[:,:3] = (rx*Rotation.from_rotvec(pose[:,:3])).as_rotvec()
        if trans is not None:
            smpl = model.body.model
            v = smpl.v_template.numpy()
            j = smpl.J_regressor[0].numpy()
            centre = j@v+beta@np.einsum('v,vck->kc',j,smpl.shapedirs.numpy())
            trans = rx.apply(trans+centre)-centre
    if sparse:
        return model.keyposes(pose,beta)
    hz = rate(data)
    grid = sample_times(len(pose),hz)
    if beta.ndim==2 and len(beta)>1:
        beta = resample(beta,grid,hz)
    shared = model.from_smpl(resample(pose,grid,hz,rot=True),beta,resample(trans,grid,hz))
    model.info.update(input_fps=hz, input_axis=axis)
    return shared

def generate(model,args):
    if args.video or args.smpl:
        if args.video and args.video.suffix.lower() != '.npz':
            if not args.video.is_file():
                raise ValueError(f'Missing video {args.video}')
            with args.video.open('rb') as stream:
                header = stream.read(16)
            if not (header[4:8] in (b'ftyp',b'moov',b'mdat',b'wide') or
                    header.startswith((b'RIFF', b'\x1aE\xdf\xa3'))):
                raise ValueError("Expected an MP4, MOV, AVI, MKV, WebM video or a .npz track")
            return model.from_video(args.video, camera=args.camera,person=args.person,cache=args.cache)
        data = read(args.smpl or args.video)
        if args.smpl:
            return body(data,model)
        if rate(data)!=30:
            raise ValueError("Expected 30 Hz video features. Resample the source clip before encoding.")
        if 'frame' in data and np.any(np.diff(data['frame'])!=1):
            raise ValueError("Frame gap in visual features. Split the track at missing frames.")
        if str(data.get('coordinate_frame','world_zup'))!='world_zup':
            raise ValueError("Video roots must be metric world_zup, not camera coordinates")
        if str(data.get('quaternion_convention','wxyz'))!='wxyz':
            raise ValueError('Convert root_rot_quat to scalar-first wxyz order')
        keys = ['root_trans','root_rot_quat']+([] if 'z' in data else ['u','v','condition'])
        for k in keys:
            pick(data,k)
        return model.from_video_features(**{k:data[k] for k in
            ('root_trans','root_rot_quat','u','v','condition','z') if k in data})
    frames = round(args.duration*30) if args.duration is not None else None
    prefix = idx = targets = None
    if args.prefix:
        data = read(args.prefix)
        if rate(data)!=30:
            raise ValueError("Use a 30 Hz shared prefix. Resample before encoding.")
        prefix = pick(data,'shared')
        if args.prefix_seconds is not None:
            cut = round(args.prefix_seconds*30)
            if cut<1 or cut>len(prefix):
                raise ValueError("--prefix-seconds is outside the supplied clip")
            prefix = prefix[:cut]
    if args.keyframes:
        data = read(args.keyframes)
        hz = rate(data)
        if 'seconds' in data:
            if 'indices' in data:
                raise ValueError('Give keyframe seconds or indices, not both')
            when = data['seconds']
            if not np.isfinite(when).all() or np.any(when<0):
                raise ValueError('Keyframe times must be finite and nonnegative')
            idx = np.rint(when*30).astype(int)
        else:
            ids = pick(data,'indices')
            if ids.dtype.kind not in 'iu' or ids.ndim!=1 or np.any(ids<0):
                raise ValueError('Keyframe indices must be a nonnegative integer vector')
            idx = np.rint(ids.astype(float)*30/hz).astype(int)
        if idx.ndim!=1 or not len(idx) or np.any(np.diff(idx)<=0):
            raise ValueError('Anchor times overlap after mapping to 30 Hz. Separate them by a frame.')
        if 'frames'in data:
            n = float(data['frames'])
            if not np.isfinite(n) or not n.is_integer() or n<1:
                raise ValueError('frames must be a positive whole number of frames')
            if frames is None:
                frames = round(n*30/hz)
        src = pick(data,'poses','pose')
        if src.ndim==2 and src.shape[1]==266:
            targets = src
        else:
            targets = body(data,model,True)
        if len(targets)!=len(idx):
            raise ValueError('Provide one pose per anchor')
    emb = np.load(args.embedding, allow_pickle=False) if args.embedding else None
    return model.compose(prompt=args.prompt, embedding=emb, frames=frames, prefix=prefix,
                         indices=idx,poses=targets,seed=args.seed,hard_anchors=args.hard_anchors)
