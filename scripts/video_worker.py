"""Isolated process for the external TRAM/VIMO stack. Reads trusted local model files."""
import gc
import json
import os
from pathlib import Path
import sys
import numpy as np

def save(path, **data):
    tmp = path.with_suffix('.partial.npz')
    np.savez(tmp, **data)
    os.replace(tmp, path)


def frames(video, dest):
    import av
    import cv2
    dest.mkdir(exist_ok=True)
    clock = []
    previous = None
    with av.open(video) as fi:
        stream = fi.streams.video[0]
        hz = float(stream.average_rate or 30)
        rot = int(float(stream.metadata.get('rotate', 0))) % 360
        src = []
        for i, frame in enumerate(fi.decode(stream)):
            image = frame.to_ndarray(format='bgr24')
            if not i:
                for sd in frame.side_data:
                    if sd.type.name == 'DISPLAYMATRIX':
                        a = np.frombuffer(bytes(sd), '<i4')
                        rot = round(np.degrees(np.arctan2(a[1], a[0]))/90)*90 % 360
            if rot:
                image = np.ascontiguousarray(np.rot90(image, -rot//90))
            if max(image.shape[:2]) > 1080:
                scale = 1080/max(image.shape[:2])
                image = cv2.resize(image, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            t = float(frame.time) if frame.time is not None else i/hz
            if src and (t <= src[-1] or t-src[-1] > .22):
                raise ValueError(f"Broken video timestamps near frame {i}. Split the source at the gap.")
            src.append(t)
            if previous is not None:
                prev, old = previous
                while len(clock)/30 <= (old+t)/2-src[0]+1e-8:
                    if not cv2.imwrite(str(dest/f'{len(clock):08}.jpg'), prev):
                        raise OSError("Cannot write video cache. Check disk space.")
                    clock.append(i-1)
            previous = image, t
    if len(src)<2:
        raise ValueError("No usable video stream")
    duration = src[-1]-src[0]+float(np.median(np.diff(src)))
    while len(clock)<round(30*duration):
        if not cv2.imwrite(str(dest/f'{len(clock):08}.jpg'),previous[0]):
            raise OSError("Cannot write video cache")
        clock.append(len(src)-1)
    if len(clock)<16:
        raise ValueError("Provide at least 16 frames at 30 Hz")
    return np.array(clock), np.asarray(src), rot


def track(cache, opts):
    import cv2
    from ultralytics import YOLO
    from scipy.optimize import linear_sum_assignment
    dest = cache/'frames'
    index, pts, rotation = frames(opts['video'], dest)
    detector = YOLO(opts['detector'])
    paths, boxes = [], []
    prev = None
    for i in range(len(index)):
        im = cv2.imread(str(dest/f'{i:08}.jpg'))
        gray = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 48)).astype(float)
        if prev is not None and abs(gray-prev).mean()>52:
            raise ValueError(f"Image discontinuity near frame {i}. Split at the cut before tracking.")
        prev = gray
        xy = detector(im, verbose=False, classes=[0], conf=.32, device=0)[0].boxes.xyxy.cpu().numpy()
        xy = xy[(xy[:,3]-xy[:,1])>im.shape[0]*.09]
        boxes.append(xy)
        active = [t for t in paths if i-t[-1][0]<=5]
        taken = set()
        if len(active) and len(xy):
            last = np.stack([t[-1][1] for t in active])
            vel = np.stack([(t[-1][1]-t[-2][1])/(t[-1][0]-t[-2][0]) if len(t)>1 else np.zeros(4) for t in active])
            pred = last + .65*vel*np.array([i-t[-1][0] for t in active])[:,None]
            a,b = pred[:,None],xy[None]
            inter = np.maximum(0, np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
            iou = inter/np.maximum(1.,(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter)
            for r,c in zip(*linear_sum_assignment(1-iou)):
                if iou[r,c]>.18:
                    active[r].append((i, xy[c]))
                    taken.add(c)
        paths.extend([[(i,x)] for j,x in enumerate(xy) if j not in taken])
        if i%60==0:
            print(f"Person detection {i+1}/{len(index)}",flush=True)
    paths = sorted(paths, key=lambda t:-len(t))
    if not paths:
        raise ValueError("No person detected. Supply a full-body, well-lit clip.")
    if opts['person'] is None and len(paths)>1 and len(paths[1])>=.8*len(paths[0]):
        desc = [f"{j}: first frame {t[0][0]}, x={int(t[0][1][0])}, {len(t)} observations" for j,t in enumerate(paths[:6])]
        raise ValueError("Multiple persistent people. Select --person NUMBER. " + " / ".join(desc))
    who = opts['person'] or 0
    if not 0<=who<len(paths):
        raise ValueError(f"Choose --person from 0 to {len(paths)-1}")
    rows = paths[who]
    ids = np.array([t[0] for t in rows])
    if ids[0]>2 or ids[-1]<len(index)-3 or len(rows)<len(index)*.8:
        raise ValueError(f"Unreliable identity continuity. Track {who} covers {ids[0]} to {ids[-1]} "
                         f"of {len(index)} frames. Split the clip at occlusions and retry.")
    xy = np.stack([t[1] for t in rows])
    target = np.stack([np.interp(np.arange(len(index)),ids,c) for c in xy.T],1).astype('f')
    save(cache/'track.npz', target=target, xy=np.concatenate(boxes),
         counts=np.array([len(b) for b in boxes]), valid=np.isin(np.arange(len(index)),ids),
         source_index=index, timestamps=pts, rotation=rotation, person=who)


def camera(cache, opts):
    import torch, cv2
    from lib.camera import run_metric_slam, align_cam_to_world
    # Older ZoeDepth asks torch.hub to query GitHub even with MiDaS already cached.
    hub = Path(torch.hub.get_dir())
    midas = Path(os.environ.get('MOOM_MIDAS',hub/'intel-isl_MiDaS_master'))
    zoe = Path(os.environ.get('TRAM_ZOE_REPO','thirdparty/ZoeDepth')).resolve()
    old_load = torch.hub.load
    def load(repo, *args, **kw):
        if repo in ('intel-isl/MiDaS', 'isl-org/ZoeDepth'):
            local = midas if 'MiDaS' in repo else zoe
            if not (local/'hubconf.py').exists():
                raise ValueError(f'Missing camera dependency at {local}. Set MOOM_MIDAS and TRAM_ZOE_REPO.')
            repo,kw['source'] = str(local),'local'
        return old_load(repo,*args,**kw)
    torch.hub.load = load
    from lib.camera.est_gravity import run_spec
    fields = np.load(cache/'track.npz')
    target = fields['target']
    folder = cache/'frames'
    paths = [str(folder/f'{i:08}.jpg') for i in range(len(target))]
    xy = np.split(fields['xy'],np.cumsum(fields['counts'])[:-1])
    h,w = cv2.imread(paths[0]).shape[:2]
    # Background motion in pixels. Never silently classify featureless footage as static.
    motion = []
    step = max(2,min(8,len(paths)//6))
    for i in np.linspace(0,len(paths)-step-1,min(len(paths)-step,32)).astype(int):
        a,b = [cv2.imread(paths[j],0) for j in [i,i+step]]
        mask = np.ones_like(a)
        for box in xy[i]:
            x,y,r,s = np.round(box).astype(int)
            mask[max(0,y-6):s+6,max(0,x-6):r+6] = 0
        corners = cv2.goodFeaturesToTrack(a,200,.01,8,mask=mask)
        if corners is None:
            continue
        loc,status,err = cv2.calcOpticalFlowPyrLK(a,b,corners,None)
        good = (status.ravel()>0)&(err.ravel()<22)
        if good.sum()>=12:
            motion.append(float(np.median(np.linalg.norm((loc-corners)[good,0],axis=1))))
    if not motion and opts['camera']=='auto':
        raise ValueError("Camera motion is ambiguous. Check background texture or specify --camera static/moving.")
    bg = float(np.percentile(motion,70)) if motion else None
    static = (bg is not None and bg < max(.7,.0013*max(w,h))) if opts['camera']=='auto' else opts['camera']=='static'
    print(f"Camera: {'static' if static else 'moving'}, background motion: {bg}",flush=True)
    focal = float(run_spec(paths[0])[0])
    if not .25*max(w,h)<focal<6*max(w,h):
        raise ValueError("Invalid camera calibration. Check orientation and field of view.")
    calib = np.array([focal,focal,w/2,h/2])
    if static:
        r,t = torch.eye(3).repeat(len(paths),1,1),torch.zeros((len(paths),3))
    else:
        from segment_anything import SamPredictor, sam_model_registry
        if not (cache/'masks.npz').is_file():
            seg = SamPredictor(sam_model_registry['vit_h'](
                checkpoint='data/pretrain/sam_vit_h_4b8939.pth').eval().cuda())
            masks = []
            for i, path in enumerate(paths):
                seg.set_image(cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB))
                people = xy[i] if fields['valid'][i] else np.vstack((xy[i],target[i]))
                masks.append(np.logical_or.reduce([seg.predict(box=b,multimask_output=False)[0][0] for b in people]))
                if i%30==0:
                    print(f"Foreground masks {i+1}/{len(paths)}",flush=True)
            save(cache/'masks.npz', masks=np.array(masks))
            del seg,masks
            gc.collect()
            torch.cuda.empty_cache()
        masks = torch.from_numpy(np.load(cache/'masks.npz')['masks']).float()
        r,t = run_metric_slam(str(folder), masks=masks, calib=calib, is_static=False)
    wr,wt,_ = align_cam_to_world(paths[0], r, t)
    wr,wt = wr.detach().cpu().numpy(),wt.detach().cpu().numpy()
    if (not np.isfinite(wt).all() or not np.isfinite(wr).all() or len(wt)!=len(paths)
            or not np.allclose(wr@wr.transpose(0,2,1),np.eye(3),atol=.003)
            or not np.allclose(np.linalg.det(wr),1.,atol=.003)):
        raise ValueError("Invalid metric camera solution. Split at camera cuts and check calibration.")
    # Single-frame calibration can be biased and monocular SLAM can drift in roll.
    # Keep independent observations so the numeric stage can assess this drift.
    from lib.camera.est_gravity import cam_wrt_world
    from thirdparty.camcalib.model import CameraRegressorNetwork
    spec = CameraRegressorNetwork().load_ckpt('data/pretrain/camcalib_sa_biased_l2.ckpt').eval().cuda()
    gravity = []
    with torch.no_grad():
        for i in np.unique(np.r_[np.arange(0,len(paths),8),len(paths)-1]):
            im = cv2.imread(paths[i])[:,:,::-1]
            _,pitch,roll = spec(im,transform_data=True)
            gravity.append([i,*cam_wrt_world(pitch,roll).numpy()[1]])
    save(cache/'camera.npz',R=wr,T=wt,K=calib,static=static,gravity=np.asarray(gravity),
         bg_px=-1. if bg is None else bg)


def visual(cache, opts):
    import torch
    from torch.utils.data import default_collate
    from lib.models import get_hmr_vimo
    from lib.datasets.track_dataset import TrackDataset
    from unittest.mock import patch
    boxes = np.load(cache/'track.npz')['target']
    K = np.load(cache/'camera.npz')['K']
    n = len(boxes)
    paths = [str(cache/'frames'/f'{i:08}.jpg') for i in range(n)]
    ds = TrackDataset(paths,boxes,dilate=1.2,img_focal=float(K[0]),img_center=K[2:].astype('f'))
    h = get_hmr_vimo(checkpoint=opts['vimo']).eval()
    state, blocks = {}, {}
    def motion_hook(module, inp, out):
        state['v'] = inp[0].transpose(0,1)
        state['pose'] = out.transpose(0,1)
    def head_hook(module, inp, out):
        if len(out)<4 or 'decoder_layer6' not in out[3]:
            raise ValueError("Use a VIMO head exposing decoder_layer6. See docs/VIDEO_FRONTEND.md.")
        state['u'] = out[3]['decoder_layer6']
    h.motion_module.l2.register_forward_hook(motion_hook)
    h.smpl_head.register_forward_hook(head_hook)
    with torch.inference_mode():
        for first in range(0,n-15,8):
            path = cache/f'window{first:08}.npz'
            if path.exists():
                continue
            last = min(n-15, first+8)
            ids = np.arange(first,last)[:,None]+np.arange(16)
            for i in list(blocks):
                if i+16<=first:
                    del blocks[i]
            starts = list(range(first//16*16,int(ids.max())+1,16))
            for start in starts:
                if start not in blocks:
                    b = {k:v.cuda() for k,v in default_collate([ds[min(n-1,j)] for j in range(start,start+16)]).items()}
                    with torch.autocast('cuda'):
                        b['features'] = h.backbone(b.pop('img')[:,:,:,32:-32]).float()
                    blocks[start] = b
            select = torch.from_numpy((ids-starts[0]).reshape(-1)).cuda()
            batch = {k:torch.cat([blocks[i][k] for i in starts])[select] for k in blocks[starts[0]]}
            batch['img'] = torch.empty(len(select),3,0,0,device='cuda')
            with patch.object(h.backbone,'forward',return_value=batch.pop('features')):
                out,_ = h(batch)
            fields = dict(**state, shape=out['pred_shape'], root=out['trans_full'], rot=out['pred_rotmat'][:,0])
            save(path,**{k:v.reshape(last-first,16,-1).float().cpu().numpy() for k,v in fields.items()})
            if first%64==0:
                print(f"VIMO windows {last}/{n-15}",flush=True)
    beta = np.median(np.concatenate([np.load(f)['shape'].reshape(-1,10)
                                     for f in sorted(cache.glob('window*.npz'))]),axis=0)
    rest = h.smpl.v_template + h.smpl.shapedirs[..., :10] @ h.smpl.v_template.new_tensor(beta)
    pelvis = (h.smpl.J_regressor[0] @ rest).detach().cpu().numpy()
    height = (rest[:,1].max()-rest[:,1].min()).item()
    save(cache/'body.npz',pelvis=pelvis,height=height)
    (cache/'visual.ok').write_text(str(n))


if __name__ == '__main__':
    verb, folder = sys.argv[1:]
    dest = Path(folder)
    opts = json.loads((dest/'request.json').read_text())
    sys.argv = [sys.argv[0]]
    root = Path.cwd()
    sys.path.insert(0,str(root))
    sys.path.insert(0,str(root/'thirdparty/DROID-SLAM/thirdparty/lietorch'))
    if verb=='camera' and os.getenv('TRAM_CAMERA_DEPS'):
        sys.path.insert(0,os.environ['TRAM_CAMERA_DEPS'])
    import cv2
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise SystemExit('The external video frontend requires a working CUDA device.')
    {'track':track,'camera':camera,'visual':visual}[verb](dest,opts)
