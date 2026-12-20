"""Free visual anchors follow replay pose blocks, independently of collider slots."""
import unittest
import numpy as np
from embuddies import World

CAM = dict(width=160,height=160,origin=[0,0,1],axes=[[1,0,0],[0,-1,0],[0,0,-1]],
           intrinsics=[160,160,79.5,79.5],visual=True)


def model():
    return dict(bodies=[
        dict(id="spare",joint=dict(type="free"),pos=[-.24,0,.2],
             parts=[dict(id="small",kind="sphere",radius=.02),
                    dict(id="toe",kind="sphere",radius=.01,pos=[.03,0,0])]),
        dict(id="part",joint=dict(type="free"),pos=[0,0,.2],
             parts=[dict(id="collision",kind="box",size=[.08,.08,.08],pos=[.02,0,0])],
             visuals=[dict(id="dot",kind="sphere",radius=.018,pos=[.1,0,0],
                           replaces=["collision"],rgba=[1,.3,.1,1])])])


class FreeSurfaces(unittest.TestCase):
    def test_pose_rotation_and_replay(self):
        w = World.load(model())
        self.addCleanup(w.close)
        self.assertEqual(w.free_bodies,("spare","part"))
        snap=w.snapshot()
        q = list(w.observe().qpos)
        def check(view,expected):
            frame=view.render(**CAM)
            self.assertEqual(frame["camera_labels"][-1],("part","dot"))
            ids=frame["part_id"]
            self.assertNotIn(3,ids)
            self.assertIn(1,ids)
            y,x=np.where(ids==4)
            np.testing.assert_allclose([x.mean(),y.mean()],expected,atol=.2)
        check(w,[99.5,79.5])
        q[7:] = [.05,0,.2,2**-.5,0,0,2**-.5]
        replay=w.replay_view(q)
        self.addCleanup(replay.close)
        check(replay,[89.5,59.5])
        check(w,[99.5,79.5])
        for _ in range(50):
            w.step([])
        w.restore(snap)
        check(w,[99.5,79.5])

    def test_external_free_mount_extends_authored_layers(self):
        w=World.load(model())
        self.addCleanup(w.close)
        panel=dict(body="spare",name="plate",color=[.2,.5,.3],format="obj",scale=[1,1,1],
                   pos=[0,0,0],quat=[1,0,0,0],finish="steel",
                   data=b"v -.03 -.03 0\nv .03 -.03 0\nv 0 .03 0\nf 1 2 3\n")
        for _ in range(2):
            w.attach_visuals([panel])
            frame=w.render(**CAM)
            self.assertEqual(set(np.unique(frame["part_id"])),{0,4,5})
            self.assertEqual(frame["part_id"][80,32],5)
        q=list(w.observe().qpos)
        q[0]=-.10
        replay=w.replay_view(q)
        self.addCleanup(replay.close)
        self.assertEqual(replay.render(**CAM)["part_id"][80,60],5)
        with self.assertRaises(ValueError):
            w.attach_visuals([dict(panel,body="part")])
        np.testing.assert_array_equal(frame["rgb"],w.render(**CAM)["rgb"])

    def test_atomic_visual_edits_leave_physics_unchanged(self):
        from embuddies.scene import edit_native
        doc=model()
        start=World.load(doc)
        self.addCleanup(start.close)
        add=dict(op="add_visual",body="part",value=dict(
            id="cap",kind="box",size=[.02,.04,.04],replaces=["collision"],rgba=[.6,.4,.3,1]))
        with self.assertRaises(ValueError):
            edit_native(doc,dict(ops=[add,add]))
        with self.assertRaises(ValueError):
            edit_native(doc,dict(ops=[add,dict(op="visual",body="part",part="cap",
                                              value=dict(replaces=["toe"]))]))
        scene,report=edit_native(doc,dict(ops=[
            add, dict(op="remove_visual",body="part",part="dot"),
            dict(op="visual_geometry",body="part",part="cap",value=dict(kind="sphere",radius=.02))]))
        self.assertEqual(report["operations"],3)
        self.assertEqual(len(doc["bodies"][1]["visuals"]),1)
        self.assertNotIn("size",scene["bodies"][1]["visuals"][0])
        view=World.load(scene)
        self.addCleanup(view.close)
        self.assertEqual(view.render(**CAM)["camera_labels"][-1],("part","cap"))
        for _ in range(100):
            self.assertEqual(start.step([]).qpos,view.step([]).qpos)
