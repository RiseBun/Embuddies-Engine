import unittest
import numpy as np
from embuddies import World, _native
from embuddies.dynamics import local_mesh
from embuddies.contact import ContactWorld

def channel():
    return dict(id="channel",kind="sweep",quat=[2**-.5,2**-.5,0,0],
                profile=[[-.1,0],[.1,0],[.1,.15],[.07,.15],[.07,.03],
                         [-.07,.03],[-.07,.15],[-.1,.15]],
                path=[[0,0,-.1],[0,0,.1]])

def scene():
    return dict(dt=.001,bodies=[
        dict(id="tray",parts=[channel()]),
        dict(id="payload",pos=[0,0,.25],joint=dict(type="free"),
             parts=[dict(id="ball",kind="sphere",radius=.02)])])

class Compound(unittest.TestCase):
    def test_opening(self):
        data=scene()
        mesh=local_mesh(channel())
        cells=_native.convex_cells(mesh)
        self.assertEqual(len(cells),5)
        self.assertAlmostEqual(sum(_native.mesh_moments(m)[0] for m in cells),.00264)
        for old, height in [(False,.05),(True,.17)]:
            if old:
                data["collision_proxies"]={"channel":"convex_hull"}
            w=ContactWorld(data)
            view=w.step([[]],700)[0]
            self.assertAlmostEqual(view["bodies"]["payload"]["pos"][2],height,delta=.0001)
            self.assertEqual(view["contacts"][0]["a"],("tray","channel"))
            self.assertEqual(view["contacts"][0]["b"],("payload","ball"))
            self.assertEqual(len(w.labels),2)

    def test_inside_wall(self):
        data=scene()
        data["bodies"][1]["pos"]=[.051,0,.09]
        c=ContactWorld(data).step([[]])[0]["contacts"]
        self.assertEqual(len(c),1)
        self.assertAlmostEqual(c[0]["normal"][0],-1.)
        self.assertAlmostEqual(c[0]["depth"],.001)

    def test_moving_compound(self):
        data=scene()
        tray=data["bodies"][0]
        tray.update(joint=dict(type="free"),velocity=[.1,0,0],omega=[0,0,.5])
        tray["parts"].append(dict(id="bar",kind="box",size=[.02,.1,.02],pos=[.11,0,.04]))
        world=World.load(data)
        self.addCleanup(world.close)
        self.assertEqual(world.free_bodies,("tray","payload"))
        opts=dict(width=1,height=1,intrinsics=[1,1,0,0],axes=[[1,0,0],[0,-1,0],[0,0,-1]])
        for x,z,i in [(.04,.03,1),(.08,.15,1),(.11,.05,2),(0,.27,3)]:
            im=world.render(origin=[x,0,1],**opts)
            self.assertEqual(im["part_id"][0,0],i)
            self.assertAlmostEqual(im["depth"][0,0],1-z,places=5)
        batch=ContactWorld(data,8,4)
        snap=batch.snapshot()
        pushed=batch.step([[]]*8,wrenches=[{"payload":[1,0,0,0,0,0]}]+[{}]*7)
        self.assertGreater(pushed[0]["bodies"]["payload"]["velocity"][0],0.)
        self.assertEqual(pushed[0]["bodies"]["tray"],pushed[1]["bodies"]["tray"])
        batch.restore(snap)
        states=batch.step([[]]*8,100)
        self.assertTrue(all(s==states[0] for s in states))
        self.assertFalse(states[0]["contacts"])
        self.assertGreater(states[0]["bodies"]["tray"]["pos"][0],.009)
        batch.restore(snap)
        self.assertEqual(batch.step([[]]*8,100),states)

    def test_follower_impulse(self):
        data=scene()
        data["bodies"][0]["parts"]=[dict(id="floor",kind="box",size=[1,1,.1])]
        ball=data["bodies"][1]
        ball["parts"]=[dict(id="top",kind="sphere",radius=.02,pos=[0,0,.06]),
                       dict(id="foot",kind="sphere",radius=.02,pos=[0,0,-.06])]
        v=ContactWorld(data).step([[]],600)[0]
        self.assertAlmostEqual(v["bodies"]["payload"]["pos"][2],.13,delta=.0001)
        self.assertEqual(v["contacts"][0]["b"],("payload","foot"))
