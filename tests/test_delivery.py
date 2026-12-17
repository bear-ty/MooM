"""Deterministic contract tests. No network requests or third-party motion samples."""
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from examples.inputs import create
from moom import LAYOUT, MooM
from moom.contact import fk
from moom.engine import activity
from moom.inputs import body, pick
from moom.mp4 import gravity_frame, world_track
from moom.output_filter import polish
from moom.timeline import check_world, sample_times, resample, constrain
from moom.archive import restore

ROOT = Path(__file__).resolve().parents[1]


def sample(name,n=60):
    d = LAYOUT[name]
    q = np.zeros((n,len(d['joints'])))
    q[::2,0] = .006
    return dict(root_trans=np.tile([0.,0.,d['root']],(n,1)).astype('f'),
                root_rot_quat=np.tile([1.,0.,0.,0.],(n,1)).astype('f'),
                dof=np.clip(q,d['lower'],d['upper']).astype('f'))


class Delivery(unittest.TestCase):
    def test_examples_finite(self):
        with tempfile.TemporaryDirectory() as d:
            create(Path(d))
            for file in list(Path(d).glob('*.npz'))+list((ROOT/'examples').glob('*.npz')):
                with np.load(file,allow_pickle=False) as f:
                    for key in f.files:
                        self.assertTrue(np.isfinite(f[key]).all())

    def test_input_validation(self):
        v = np.array([0])
        np.testing.assert_array_equal(pick(dict(poses=v,pose=v),'pose','poses'),v)
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            pick(dict(poses=v,pose=v+1),'pose','poses')
        with self.assertRaisesRegex(ValueError,'Non-finite'):
            pick(dict(poses=np.array([np.nan])),'poses')
        self.assertEqual(activity('A person walks forward.'),'walk')
        self.assertEqual(activity('walk ahead then stop'),'free')
        self.assertEqual(activity('walk forward three steps'),'free')

    def test_time(self):
        x = np.zeros((60,3))
        x[:,2] = np.where(np.arange(60)<30,3.12,-3.12)
        for hz in (24,30,60):
            y = resample(x,sample_times(60,hz),hz,rot=True)
            self.assertEqual(len(y),round(60*30/hz))
            self.assertGreater(np.abs(y[:,2]).min(),3.)
        with self.assertRaises(ValueError):
            sample_times(60,np.nan)

    def test_camera_checks(self):
        t = sample('g1')
        q,p = t['root_rot_quat'],t['root_trans']
        q[1::2] *= -1
        check_world(p,q)
        q[0] = 0
        with self.assertRaisesRegex(ValueError,'quaternion'):
            check_world(p,q)
        q[0,0] = 1
        p[16,0] = 1
        with self.assertRaisesRegex(ValueError,'15 to 16'):
            check_world(p,q)
        r = Rotation.from_euler('y',np.full(60,12.),degrees=True).as_matrix()
        align,error = gravity_frame(r,np.array([[0,0,0,1],[59,0,0,1]]),True)
        self.assertAlmostEqual(error,12)
        np.testing.assert_allclose(align@r,np.repeat(np.eye(3)[None],60,axis=0),atol=1e-7)

    def test_no_time_varying_translation_correction(self):
        n = 64
        r = Rotation.from_euler('y',np.linspace(0,70,n),degrees=True).as_matrix()
        inv = r.transpose(0,2,1)
        center = np.tile([0.,0.,2.],(n,1))
        target = np.c_[np.linspace(0.,3.,n),np.zeros(n),np.full(n,.90)]
        shift = target - np.einsum('nij,nj->ni',r,center)
        pelvis,world_r,world_t,pose,rigid = world_track(r,shift,center,inv,70.)
        self.assertFalse(rigid)
        np.testing.assert_allclose(pelvis,target,atol=1.e-7)
        np.testing.assert_array_equal(world_r,r)
        np.testing.assert_array_equal(world_t,shift)
        np.testing.assert_allclose(pose,np.repeat(np.eye(3)[None],n,axis=0),atol=1.e-7)

    def test_soles_and_filter(self):
        for name in LAYOUT:
            t = sample(name)
            loc,h,chains = fk(t,name,jac=True)
            self.assertTrue(np.isfinite(h).all())
            for side,(j,ids) in enumerate(chains):
                step = dict(t,dof=t['dof'].astype('d'))
                step['dof'][:,ids[0]] += 1.e-6
                np.testing.assert_allclose((fk(step,name)[0][:,side]-loc[:,side])/1.e-6,
                                           j[:,:,0],atol=2.e-6)
            out,diag = polish(t,name,{'prefix':12,'anchors':[23,38]})
            fixed = np.r_[0:12,23,38,59]
            for key in t:
                np.testing.assert_array_equal(out[key][fixed],t[key][fixed])
            self.assertLessEqual(diag['d3_after'],diag['d3_before']+1e-8)
            self.assertTrue(np.isfinite(out['dof']).all())
            self.assertLessEqual(np.max(np.abs(fk(out,name)[1].min(1)-h.min(1))),.00351)

    def test_fast_motion_filter(self):
        t = sample('g1')
        t['dof'][30,0] = .66
        out,diag = polish(t,'g1',{})
        self.assertTrue(diag['fast_motion'])
        self.assertLessEqual(diag['gain'],.4)
        self.assertLessEqual(np.max(abs(t['dof']-out['dof'])),.01121)

    def test_pins_and_history(self):
        x = np.random.default_rng(2).normal(size=(60,266)).astype('f')
        y = x*.9
        ids = np.array([15,18,45])
        z,_ = constrain(x,y,ids,15,lambda a:dict(dof=a[:,:29]),True)
        np.testing.assert_array_equal(z[:15],x[:15])
        cols = np.r_[0:256,258,260:266]
        np.testing.assert_allclose(z[ids][:,cols],y[ids][:,cols],atol=1e-6)
        np.testing.assert_array_equal(x[:,[256,257,259]],z[:,[256,257,259]])
        t = sample('g1')
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/'archive.npz'
            np.savez(f,shared=x,**{'g1_'+k:v for k,v in t.items()})
            later = sample('g1')
            later['root_trans'][:,2] += .02
            restore(f,dict(g1=later),z,15)
            for key in t:
                np.testing.assert_array_equal(t[key][:15],later[key][:15])
            with self.assertRaisesRegex(ValueError,'different motions'):
                restore(f,dict(g1=later),y,15)

    @unittest.skipUnless(os.getenv('SMPL_MODEL'),'Requires locally licensed SMPL')
    def test_y_axis_shape_and_rate(self):
        e = MooM(os.getenv('MOOM_WEIGHTS'))
        p = np.zeros((60,72),'f')
        trans = np.zeros((60,3),'f')
        trans[:,0] = np.linspace(0,500,60)
        for b in [np.zeros(10,'f'),np.zeros((60,10),'f')]:
            x = body(dict(poses=p,transl=trans,betas=b,units='mm',fps=60,up_axis='Y'),e)
            self.assertEqual(x.shape,(30,266))
            self.assertTrue(np.isfinite(x).all())
            self.assertGreater(np.linalg.norm(e.decode(x)['g1']['root_trans'][-1,:2]),.25)

    def test_space_and_interruption(self):
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location('local_weights',ROOT/'scripts/download_weights.py')
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            with patch.object(mod.shutil,'disk_usage',return_value=type('Usage',(),{'free':10})):
                with self.assertRaisesRegex(OSError,'Free at least'):
                    mod.install(target=target)
            with patch.object(mod,'fetch',side_effect=RuntimeError('interrupted')):
                with self.assertRaisesRegex(RuntimeError,'interrupted'):
                    mod.install(target=target)
            self.assertEqual(list(target.iterdir()),[])
