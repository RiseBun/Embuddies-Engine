import tempfile
import unittest
from pathlib import Path

import numpy as np
import mujoco as mj

from embuddies import load_model
from embuddies.contact import ContactWorld
from embuddies.scene import compile_scene


def cube(key, z, size, **kwargs):
    return dict(id=key,pos=[0,0,z],parts=[dict(id=key+"_shape",kind="box",
                size=size,density=500,friction=0.8)],**kwargs)


def table():
    return cube("table",0.05,[1,1,0.1])


def drop():
    return dict(dt=0.001,analytic_collisions=True,bodies=[
        table(),cube("payload",0.35,[0.1]*3,joint=dict(type="free"))])


def gripper(mu):
    obj = cube("payload",0.14,[0.06,0.06,0.08],joint=dict(type="free"))
    obj["parts"][0]["friction"] = mu
    scene = dict(dt=0.001,analytic_collisions=True,bodies=[table(),obj])
    for name,side in [("lift",0),("left",-1),("right",1)]:
        b = cube(name,0.14 if side else 0.3,[0.02,0.05,0.06],gravcomp=1,
                 joint=dict(type="slide",axis=[-side,0,0] if side else [0,0,1],
                            range=[-0.1,0.3],armature=0.17,damping=40,kp=2000))
        if side:
            b.update(parent="lift",pos=[side*0.055,0,-0.16])
        scene["bodies"].append(b)
    return scene


class Contacts(unittest.TestCase):
    def test_reference(self):
        with tempfile.TemporaryDirectory() as d:
            scene = drop()
            compile_scene(scene,Path(d))
            model = load_model(Path(d)/"world.xml")
            data = mj.MjData(model)
            sim = ContactWorld(scene)
            for steps in (120,880):
                mj.mj_step(model,data,nstep=steps)
                result = sim.step([[]],steps)[0]
                z = result["bodies"]["payload"]["pos"][2]
                mj.mj_forward(model,data)
                ref = data.body("payload").xpos[2]
                print("drop",result["tick"],z,ref)
                self.assertLess(abs(z-ref), 0.001 if steps==880 else 1e-10)
            self.assertAlmostEqual(sum(c["force"][2] for c in result["contacts"]),4.905,places=5)

    def test_grasp_parallel_restore(self):
        for mu in (0.8,0.):
            w = ContactWorld(gripper(mu),8,4)
            w.step([[0,0.019,0.019]]*8,300)
            snap = w.snapshot()
            for i in range(1,51):
                w.step([[i*0.002,0.019,0.019]]*4+[[0,0,0]]*4,10)
            end = w.step([[0.1,0.019,0.019]]*4+[[0,0,0]]*4,200)
            heights = [x["bodies"]["payload"]["pos"][2] for x in end]
            print("parallel grasp",mu,heights[0],heights[4])
            self.assertAlmostEqual(heights[0],0.24 if mu else 0.14,delta=0.003)
            self.assertAlmostEqual(heights[4],0.14,delta=0.001)
            with self.assertRaises(ValueError):
                w.step([[0,0,0]]*7+[[]])
            self.assertEqual(w.observe(),end)
            w.restore(snap)
            first = w.step([[0,0,0]]*8,100)
            w.restore(snap)
            self.assertEqual(w.step([[0,0,0]]*8,100),first)

    def test_oriented_box_and_sphere(self):
        s = drop()
        obj = s["bodies"][1]
        obj["quat"] = [np.cos(0.17),0,np.sin(0.17),0]
        sim = ContactWorld(s)
        end = sim.step([[]],1500)[0]
        self.assertAlmostEqual(end["bodies"]["payload"]["pos"][2],0.15,delta=0.001)
        obj["parts"][0].update(kind="sphere",radius=0.04)
        sim = ContactWorld(s)
        self.assertAlmostEqual(sim.step([[]],1000)[0]["bodies"]["payload"]["pos"][2],0.14,delta=0.001)
