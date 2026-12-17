"""Check a local installation without network access or model downloads."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()


def video_check():
    from moom.mp4 import settings, video_env
    env = video_env()
    repo,py,detector,vimo = settings()
    hub = Path(env.get('TORCH_HOME',Path.home()/'.cache/torch'))/'hub'
    needs = [repo/'data/pretrain'/x for x in ['sam_vit_h_4b8939.pth','droid.pth']]
    needs += [repo/'data/smpl/SMPL_NEUTRAL.pkl',
              Path(env.get('MOOM_MIDAS',hub/'intel-isl_MiDaS_master'))/'hubconf.py',
              Path(env.get('TRAM_ZOE_REPO',repo/'thirdparty/ZoeDepth'))/'hubconf.py',
              hub/'checkpoints/ZoeD_M12_N.pt']
    missing = [str(x) for x in needs if not x.is_file()]
    if missing:
        raise ValueError('Missing optional models or sources\n  '+'\n  '.join(missing))
    if 'decoder_layer6' not in (repo/'lib/models/hmr_vimo.py').read_text():
        raise ValueError('Expected a feature-enabled VIMO checkout. See docs/VIDEO_FRONTEND.md.')
    lie = str(repo/'thirdparty/DROID-SLAM/thirdparty/lietorch')
    # Separate processes match the worker. Camera and VIMO can use different timm releases.
    for label,source,first in [
        ('visual','import av, cv2, ultralytics, timm; from lib.models import get_hmr_vimo',''),
        ('camera','import segment_anything, lietorch, droid_backends, torch_scatter; '
         'from lib.camera.masked_droid_slam import run_metric_slam; '
         'from lib.camera.est_gravity import cam_wrt_world; '
         'from thirdparty.camcalib.model import CameraRegressorNetwork; '
         'CameraRegressorNetwork().load_ckpt("data/pretrain/camcalib_sa_biased_l2.ckpt")',
         env.get('TRAM_CAMERA_DEPS',''))
    ]:
        env['PYTHONPATH'] = os.pathsep.join(filter(None,[first,str(repo),lie,env.get('MOOM_VIDEO_PATH')]))
        trial = subprocess.run([py,'-B','-c','import torch\n'+source+'\n'
                                'if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")\n'
                                'print(torch.__version__, torch.cuda.get_device_name())'],
                               env=env,cwd=repo,capture_output=True,text=True)
        if trial.returncode:
            raise ValueError(f"{label} self-test failed. {trial.stderr[-500:].strip()}")
        print(label,trial.stdout.strip().splitlines()[-1])
    print('Video files, camera calibration, CUDA extensions and worker imports verified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',action='store_true',help='Require the external MP4 environment')
    parser.add_argument('--weights',type=Path,default=os.environ.get('MOOM_WEIGHTS',ROOT/'checkpoints'))
    parser.add_argument('--t5-path',default=os.getenv('MOOM_T5'))
    args = parser.parse_args()
    import torch
    print('Python',sys.version.split()[0], 'Torch',torch.__version__,
          'GPU',torch.cuda.get_device_name() if torch.cuda.is_available() else 'unavailable (CPU core)')
    print('Disk free at project',round(shutil.disk_usage(ROOT).free/2**30,1),'GiB')
    fail = False
    for row in (ROOT/'checkpoints/SHA256SUMS.txt').read_text().splitlines():
        sha,name = row.split()
        path = args.weights/name
        ok = path.is_file() and digest(path)==sha
        print(name,'verified' if ok else 'missing or invalid. Run scripts/download_weights.py')
        fail |= not ok
    from moom.engine import default_body_model
    smpl = default_body_model()
    print('SMPL', 'path found' if smpl and Path(smpl).is_file() else 'optional, set SMPL_MODEL for body parameters')
    t5 = Path(args.t5_path).expanduser() if args.t5_path else None
    if t5 and (t5/'config.json').is_file() and (t5/'spiece.model').is_file() and (
            any(t5.glob('*.safetensors')) or any(t5.glob('pytorch_model*.bin'))):
        print('T5 local files found',t5)
    else:
        print('T5 optional. Provide a complete MOOM_T5 directory or allow the first download (~11 GB).')
    if args.video:
        video_check()
    else:
        print('MP4 optional. Run python scripts/doctor.py --video to check it.')
    return int(fail)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (OSError,ValueError,ImportError,RuntimeError) as exc:
        sys.exit(f'Installation check failed. {exc}')
