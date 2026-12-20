"""Geometry regressions for the native-only and dual-backend builds."""
import unittest

import numpy as np
from embuddies import World
from embuddies.contact import ContactWorld
from embuddies.dynamics import properties
from embuddies._native import primitive


CYL = dict(id="rim",kind="cylinder",radius=0.04,height=0.13)
TETRA = dict(id="hull",kind="mesh",
             vertices=[[0.,0.,0.],[0.1,0.,0.],[0.,0.1,0.],[0.,0.,0.1]],
             faces=[[0,2,1],[0,1,3],[0,3,2],[1,2,3]])


def pair(shape, other, pos):
    return dict(dt=0.001,bodies=[dict(id="support",parts=[shape]),
                dict(id="probe",joint=dict(type="free"),pos=pos,parts=[other])])


def drop(angle=0.,part=CYL):
    floor = dict(id="floorbox",kind="box",size=[2.,2.,0.1])
    scene = pair(floor,part,[0.,0.,0.41])
    scene["bodies"][0]["pos"] = [0.,0.,0.1]
    scene["bodies"][1]["quat"] = [np.cos(angle/2),0.,np.sin(angle/2),0.]
    return scene


class NativeGeometry(unittest.TestCase):
    def test_curved_clearance(self):
        ball = dict(id="ball",kind="sphere",radius=0.005)
        for shape in [ball,dict(id="probe_box",kind="box",size=[0.01]*3),
                      dict(id="tube",kind="cylinder",radius=0.005,height=0.01)]:
            scene = pair(CYL,shape,[0.036,0.036,0.])
            self.assertFalse(ContactWorld(scene).step([[]])[0]["contacts"])
            old = dict(scene,cylinder_proxy="box")
            self.assertTrue(ContactWorld(old).step([[]])[0]["contacts"])
            scene["bodies"][1]["pos"] = [0.043,0.,0.]
            self.assertTrue(ContactWorld(scene).step([[]])[0]["contacts"])
        ob = ContactWorld(pair(CYL,ball,[0.043,0.,0.])).step([[]])[0]
        self.assertAlmostEqual(ob["contacts"][0]["depth"],0.002,places=10)

    def test_cylinder_sensor(self):
        w = World.load(dict(bodies=[dict(id="tube",parts=[CYL])]))
        self.addCleanup(w.close)
        opts = dict(width=1,height=1,intrinsics=[1,1,0,0],axes=[[1,0,0],[0,-1,0],[0,0,-1]])
        self.assertEqual(w.render(origin=[0.035,0.035,1.],**opts)["part_id"][0,0],0)
        self.assertAlmostEqual(w.render(origin=[0,0,1.],**opts)["depth"][0,0],0.935)
        opts["axes"] = [[0,1,0],[0,0,-1],[-1,0,0]]
        image = w.render(origin=[1,0.024,0],**opts)
        self.assertAlmostEqual(image["depth"][0,0],0.968)
        np.testing.assert_allclose(image["normal"][0,0],[0.8,0.6,0],atol=1e-6)

    def test_flat_support(self):
        for angle,height in [(0.,0.215),(np.pi/2,0.19)]:
            sim = ContactWorld(drop(angle))
            view = sim.step([[]],1500)[0]
            obj = view["bodies"]["probe"]
            np.testing.assert_allclose(obj["pos"],[0,0,height-1e-5],atol=1e-6)
            self.assertAlmostEqual(sum(c["force"][2] for c in view["contacts"]),
                                   600*np.pi*0.04**2*0.13*9.81,delta=1e-4)

    def test_compliance_equilibrium(self):
        scene = drop()
        scene["contact_response"] = dict(stiffness=10000,damping=100)
        sim = ContactWorld(scene)
        end = sim.step([[]],1500)[0]
        sink = 0.215-end["bodies"]["probe"]["pos"][2]
        supported = sum(c["force"][2] for c in end["contacts"])
        self.assertAlmostEqual(4*10000*sink,supported,delta=1e-5)
        scene["contact_response"]["stiffness"] = -1
        with self.assertRaises(ValueError):
            ContactWorld(scene)

    def test_relaxation(self):
        from embuddies.cuda_contact_audit import box
        part = dict(id="sphere",kind="sphere",radius=.02,friction=.8)
        ball = dict(id="probe",joint=dict(type="free"),pos=[0,0,.11],parts=[part])
        params = dict(time_constant=.02,damping_ratio=1.)
        scene = dict(dt=.001,bodies=[box("floor",[0,0,-.02],[1,1,.04]),ball],
                     contact_response=params)
        def trace(density):
            part["density"] = density
            sim = ContactWorld(scene)
            return [sim.step([[]],5)[0]["bodies"]["probe"]["pos"][2] for _ in range(100)]
        z = trace(300.)
        np.testing.assert_allclose(z,trace(3000.),atol=1e-12,rtol=0)
        self.assertLess(min(z),.015)
        self.assertAlmostEqual(z[-1],.02,delta=.0005)
        for t,r in [(.001,1.),(.02,.1),(.02,float("inf"))]:
            params.update(time_constant=t,damping_ratio=r)
            with self.assertRaises(ValueError):
                ContactWorld(scene)

    def test_bevel_sources(self):
        from embuddies.dynamics import local_mesh
        from embuddies._native import convex_cells, mesh_moments
        for source in [dict(kind="cylinder",radius=.04,height=.1),
                       dict(kind="sweep",profile=[[0,0],[.1,0],[.03,.08]],
                            path=[[0,0,0],[.04,0,.1]]),
                       dict(kind="mesh",vertices=TETRA["vertices"],faces=TETRA["faces"])]:
            recipe=dict(kind="bevel",radius=.003,segments=2,source=source)
            mesh=local_mesh(recipe)
            self.assertEqual(len(convex_cells(mesh)),1)
            self.assertGreater(mesh_moments(mesh)[0],0)
            shifted=local_mesh(dict(recipe,pos=[.02,-.04,.12]))
            np.testing.assert_allclose(np.array(mesh[0])+[.02,-.04,.12],shifted[0])

    def test_bevel_rejects_bore(self):
        from embuddies.dynamics import local_mesh
        source=dict(kind="difference",operands=[dict(kind="box",size=[.1,.1,.1]),
                                                dict(kind="box",size=[.02,.02,.2])])
        with self.assertRaisesRegex(ValueError,"convex"):
            local_mesh(dict(kind="bevel",radius=.003,segments=2,source=source))

    def test_tetrahedron(self):
        for shape in [dict(id="ball",kind="sphere",radius=0.007),
                      dict(id="small",kind="box",size=[0.01]*3)]:
            self.assertFalse(ContactWorld(pair(TETRA,shape,[0.06]*3)).step([[]])[0]["contacts"])
            self.assertTrue(ContactWorld(pair(TETRA,shape,[0.033]*3)).step([[]])[0]["contacts"])
        w = World.load(dict(bodies=[dict(id="tetra",parts=[TETRA])]))
        self.addCleanup(w.close)
        img = w.render(1,1,origin=[0.02,0.03,1.],axes=[[1,0,0],[0,-1,0],[0,0,-1]])
        self.assertAlmostEqual(img["depth"][0,0],0.95)
        np.testing.assert_allclose(img["normal"][0,0],np.full(3,1/np.sqrt(3)),atol=1e-6)

    def test_tensor_and_noncentral_free_mesh(self):
        mass,center,inertia = properties([TETRA])
        self.assertAlmostEqual(mass,0.1)
        np.testing.assert_allclose(center,[0.025]*3)
        np.testing.assert_allclose(np.diag(inertia),[0.000075]*3)
        self.assertAlmostEqual(inertia[0][1],0.0000125)
        v,f = primitive("box",[0.08,0.08,0.13])
        part = dict(id="solid",kind="mesh",vertices=(np.array(v)+[0.04,0,0]).tolist(),faces=f)
        sim = ContactWorld(drop(part=part))
        end = sim.step([[]],1500)[0]
        np.testing.assert_allclose(end["bodies"]["probe"]["pos"],[0,0,0.21499],atol=1e-6)
        self.assertAlmostEqual(sum(c["force"][2] for c in end["contacts"]),4.897152,delta=1e-4)

class MassIntegration(unittest.TestCase):
    def test_explicit_properties_follow_free_body(self):
        from embuddies.contact import compile_contact
        scene = drop()
        override = dict(mass=.3, com=[0.,0.,.001],tensor=np.diag([.01,.012,.008]).tolist())
        scene["bodies"][1]["inertial"] = override
        _, _, (_, _, colliders, _) = compile_contact(scene)
        self.assertEqual(colliders[1][3],.3)
        self.assertEqual(colliders[1][-2], (override["com"],override["tensor"]))
        state = ContactWorld(scene).step([[]],1500)[0]
        self.assertAlmostEqual(sum(c["force"][2] for c in state["contacts"]), .3*9.81, delta=1e-5)
        override["mass"] = 0.
        with self.assertRaises(ValueError):
            compile_contact(scene)

    def test_scaled_numpy_parts(self):
        from embuddies.dynamics import properties
        part = dict(kind="box", size=np.array([1.,2.,3.]), density=np.float32(2.),
                    pos=np.array([0.,1.,0.]), scale=.5)
        mass, center, tensor = properties([part])
        self.assertEqual(mass,1.5)
        np.testing.assert_allclose(center,[0.,1.,0.])
        np.testing.assert_allclose(np.diag(tensor),np.array([13.,10.,5.])/32.)
        with self.assertRaises(ValueError):
            properties([dict(part,density=np.inf)])
