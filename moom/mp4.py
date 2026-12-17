"""Numeric process boundary between the video stack and MooM. No user pickle inputs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .frontend import local_condition
from .timeline import check_world

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / 'scripts/video_worker.py'
UP = np.array([[1,0,0], [0,0,-1], [0,1,0]], float)
BASIS = np.array([[0,1,0], [0,0,1], [1,0,0]], float)


def video_env():
    """Keep the two PyTorch installations and their model caches independent."""
    env = os.environ.copy()
    home = ROOT / 'local/video'
    repo = home / 'frontend'
    if not env.get('MOOM_TRAM') and not env.get('MOOM_VIDEO_PYTHON'):
        env.update(MOOM_TRAM=str(repo), MOOM_VIDEO_PYTHON=str(ROOT / '.video-venv/bin/python'),
                   TORCH_HOME=str(home / 'torch'), TRAM_CAMERA_DEPS=str(home / 'camera-timm'),
                   TRAM_ZOE_REPO=str(repo / 'thirdparty/ZoeDepth'),
                   BRPLUS_SMPL_ROOT=str(repo / 'data/smpl'), YOLO_CONFIG_DIR=str(home / 'yolo'))
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', YOLO_OFFLINE='True')
    env.pop('PYTHONHOME', None)
    return env


def settings():
    env = video_env()
    root = Path(env.get('MOOM_TRAM', '')).expanduser().resolve()
    py = env.get('MOOM_VIDEO_PYTHON')
    detector = Path(env.get('MOOM_DETECTOR',root/'assets/yolo/yolov8x.pt')).expanduser()
    vimo = Path(env.get('MOOM_VIMO',root/'data/pretrain/vimo_checkpoint.pth.tar')).expanduser()
    if not (root/'lib/models/hmr_vimo.py').is_file() or not py or not Path(py).is_file():
        raise ValueError('Run bash scripts/setup_environment.sh --video --smpl /path/to/SMPL_NEUTRAL.pkl '
                         'to enable MP4. See docs/VIDEO_FRONTEND.md.')
    for path in [detector,vimo,root/'data/pretrain/camcalib_sa_biased_l2.ckpt']:
        if not path.is_file():
            raise ValueError(f'Missing video resource {path}. See docs/VIDEO_FRONTEND.md.')
    return root,py,detector.resolve(),vimo.resolve()


def identify(video, camera, person, root, detector, vimo):
    dig = hashlib.sha256(WORKER.read_bytes())
    dig.update(str((camera,person,root)).encode())
    for f in [vimo,detector,root/'lib/models/hmr_vimo.py',root/'data/pretrain/droid.pth',
              root/'data/pretrain/camcalib_sa_biased_l2.ckpt',root/'data/pretrain/sam_vit_h_4b8939.pth']:
        if f.exists():
            stat=f.stat()
            dig.update(str((f,stat.st_size,stat.st_mtime_ns)).encode())
    with video.open('rb') as fd:
        for block in iter(lambda: fd.read(2**20), b''):
            dig.update(block)
    return dig.hexdigest()


def gravity_frame(rot, observations, fixed):
    """Map independent sparse camera up vectors into the SLAM world."""
    from scipy.ndimage import gaussian_filter1d
    t = observations[:,0].astype(int)
    g = np.einsum('nij,nj->ni',rot[t],observations[:,1:])
    if not np.isfinite(g).all() or (np.linalg.norm(g,axis=1)<.9).any():
        raise ValueError("Unreliable camera gravity. Split the clip and check calibration.")
    up = np.array([0.,0.,1.])
    errors = np.rad2deg(np.arccos(g[:,2].clip(-1,1)))
    avg = np.median(g,axis=0)
    if fixed or np.percentile(np.linalg.norm(g-avg,axis=1),90)<.155:
        gr = np.broadcast_to(avg,(len(rot),3)).copy()
    else:
        interp = np.column_stack([np.interp(np.arange(len(rot)),t,a) for a in g.T])
        gr = gaussian_filter1d(interp,4,axis=0,mode='nearest')
    gr /= np.maximum(np.linalg.norm(gr,axis=1,keepdims=True),1.e-8)
    if gr[:,2].min() < -.25:
        raise ValueError("Invalid camera orientation. Split at cuts and check camera roll.")
    rotvec = np.cross(gr,up)
    sin = np.linalg.norm(rotvec,axis=1,keepdims=True)
    rotvec *= np.arctan2(sin,gr[:,2:3])/np.maximum(sin,1.e-10)
    return Rotation.from_rotvec(rotvec).as_matrix(),float(errors.max())


def world_track(base, shift, center, align, mismatch):
    # A per-frame orientation cue supplies no translation constraint. Only a
    # consistent rigid basis change may act on the camera centres and positions.
    stable = mismatch <= 22. and np.allclose(align,align[:1],atol=1.e-6,rtol=0)
    position_R = align @ base if stable else base
    position_T = shift @ align[0].T if stable else shift
    pelvis = np.einsum('nij,nj->ni',position_R,center) + position_T
    return pelvis,position_R,position_T,align@base,stable


@torch.no_grad()
def assemble(model, folder):
    camera = dict(np.load(folder/'camera.npz',allow_pickle=False))
    data = dict(np.load(folder/'track.npz',allow_pickle=False))
    n = len(data['source_index'])
    if len(camera['R']) != n or n < 16 or len(camera['T']) != n:
        raise ValueError("Camera, observations and timestamps must span the same 16+ frames")
    z,xyz,rot = [],[],[]
    for first in range(0,n-15,8):
        with np.load(folder/f'window{first:08}.npz',allow_pickle=False) as part:
            cond = local_condition(torch.from_numpy(part['pose']),torch.from_numpy(part['shape']))
            emb = model.codec.rgb(torch.from_numpy(part['u']),torch.from_numpy(part['v']),cond).numpy()
            if len(emb) != min(8,n-15-first):
                raise ValueError("Incomplete VIMO feature cache. Remove the affected window and retry.")
            for j,row in enumerate(emb):
                start=first+j
                cut = slice(0 if start==0 else 8,16 if start==n-16 else 9)
                z.append(row[cut])
                xyz.append(part['root'][j,cut])
                rot.append(part['rot'][j,cut])
    z = np.concatenate(z)
    if z.shape != (n,256):
        raise ValueError("Invalid visual window stitching")
    from .codec import LAYOUT
    shape = np.load(folder/'body.npz',allow_pickle=False)
    if not 1.0 < float(shape['height']) < 2.5:
        raise ValueError("Unreliable VIMO body height. Check the tracked person.")
    scale = LAYOUT['g1']['height']/float(shape['height'])
    base = UP @ camera['R']
    center = np.concatenate(xyz) + shape['pelvis']
    align, mismatch = gravity_frame(base,camera['gravity'],bool(camera['static']))
    pelvis,extrinsic,adjusted_t,pose_R,rigid = world_track(
        base,camera['T']@UP.T,center,align,mismatch)
    world = pelvis * scale
    native = pose_R @ np.concatenate(rot).reshape(n,3,3) @ BASIS
    quat = Rotation.from_matrix(native).as_quat()[:,[3,0,1,2]]
    check_world(world,quat)
    result = model.from_video_features(world,quat,z=z)
    model.info['video'] = dict(camera='static' if bool(camera['static']) else 'masked DROID-SLAM + ZoeDepth',
        translation_basis='constant gravity alignment' if rigid else 'original SLAM',
        gravity='multi-frame SPEC', max_gravity_disagreement_deg=mismatch, focal_px=float(camera['K'][0]), background_motion_px=float(camera['bg_px']),
        person=int(data['person']), interpolated_frames=np.flatnonzero(~data['valid']).tolist(),
        rotation_degrees=int(data['rotation']), frames=n, source_frames=len(data['timestamps']),
        inputs='frozen VIMO, 16-frame windows', scale_g1=scale, estimated_body_height_m=float(shape['height']),
        world='Z-up. Remove per-robot support offsets before inverse heading and translation.')
    # Detect slow drift that a frame-to-frame discontinuity test would miss.
    # Large elevation changes can be real (e.g. stairs). Never flatten them.
    z_span = float(np.ptp(world[:,2]))
    bg = float(camera['bg_px'])
    reasons = []
    if not rigid:
        reasons.append('Unstable gravity correction applied to body orientation only. Verify camera translation.')
    if mismatch > 22:
        reasons.append('Camera drift relative to gravity. World trajectory requires manual review.')
    if z_span > .55:
        reasons.append('Large vertical excursion. Verify gravity, stairs or camera drift.')
    if not bool(camera['static']) and bg > .06*camera['K'][0]:
        reasons.append('Fast camera motion. Check world scale and heading before playback.')
    model.info['video'].update(world_quality='review' if reasons else 'unverified',
                               root_z_range_m=z_span, flags=reasons)
    model.video_arrays = dict(world_from_camera_R=extrinsic,world_from_camera_T=adjusted_t,
        pose_R=pose_R,slam_R=base,slam_T=camera['T']@UP.T,gravity_samples=camera['gravity'],
        metric_pelvis=pelvis,g1_scale=scale,
        tracked=data['valid'],K=camera['K'],source_index=data['source_index'],source_seconds=data['timestamps'],
        native_root=world,native_wxyz=quat)
    return result


def run_clip(model, video, cache, camera, person, cfg):
    root,py,detector,vimo = cfg
    cache.mkdir(exist_ok=True,parents=True,mode=0o700)
    req = dict(video=str(video),detector=str(detector),vimo=str(vimo),camera=camera,person=person)
    (cache/'request.json').write_text(json.dumps(req))
    env = video_env()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(root), env.get('MOOM_VIDEO_PATH')]))
    for job,marker in [('track','track.npz'),('camera','camera.npz'),('visual','visual.ok')]:
        if (cache/marker).is_file():
            continue
        print(f'Video stage {job} ...', file=sys.stderr,flush=True)
        log = cache/(job+'.log')
        with log.open('w') as stream:
            cmd = [py,'-Bu',str(WORKER),job,str(cache)]
            run = subprocess.run(cmd,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if run.returncode:
            end = log.read_text(errors='replace').strip().splitlines()
            msg = end[-1][:380] if end else f'Worker exited with status {run.returncode}'
            raise ValueError(f'Video {job} failed. {msg} Check video resources and --cache logs.')
    return assemble(model,cache)


def read_clip(model, file, *, cache=None, camera='auto', person=None):
    video = Path(file).expanduser().resolve(strict=True)
    cfg = settings()
    if camera not in ('auto','static','moving'):
        raise ValueError('Choose auto, static or moving camera')
    if cache is None:
        with tempfile.TemporaryDirectory(prefix='moom-video-') as folder:
            return run_clip(model,video,Path(folder),camera,person,cfg)
    key = identify(video,camera,person,cfg[0],cfg[2],cfg[3])
    folder = Path(cache).resolve()/key
    return run_clip(model,video,folder,camera,person,cfg)
