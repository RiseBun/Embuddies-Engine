import json
import unittest
from pathlib import Path
from copy import deepcopy
from embuddies import World
from embuddies.scene import edit_native


class NativeEdits(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        self.src = json.loads((root/"linear.json").read_bytes())
        self.patch = json.loads((root/"workcell-edit.json").read_bytes())

    def test_transaction(self):
        before = deepcopy(self.src)
        doc, report = edit_native(self.src, self.patch)
        self.assertEqual(before, self.src)
        self.assertEqual(report["operations"], 7)
        self.assertEqual(report["penetration"], 0.)
        self.assertEqual(report["changed_bodies"], ["carrier", "linear", "payload"])
        self.assertEqual(doc["bodies"][1]["joint"]["damping"], 34)
        self.assertNotIn("radius", doc["bodies"][1]["parts"][1])
        index = report["parts"].index(["carrier","foot"])
        self.assertAlmostEqual(report["bounds"][index][0][2], .04)
        self.assertEqual(edit_native(doc, {"ops":[]})[1]["base"], report["revision"])
        with self.assertRaisesRegex(ValueError,"stale"):
            edit_native(doc, dict(self.patch, base=report["base"]))
        w = World.load(doc)
        try:
            self.assertEqual(w.free_bodies, ("payload","carrier"))
            self.assertTrue(w.control_interval([.2], 110).active_steps[index])
        finally:
            w.close()
        reduced, _ = edit_native(doc, dict(ops=[dict(op="remove_part", body="carrier",part="boss"),
                                                dict(op="remove_body",body="carrier")]))
        self.assertEqual(len(reduced["bodies"]), 3)

    def test_rejections(self):
        original = deepcopy(self.src)
        for bad in [dict(op="remove_body",body="payload"),
                    dict(op="part",body="linear",part="sled",value=dict(density=-1)),
                    dict(op="part",body="linear",part="sled",value=dict(finish="wrong")),
                    dict(op="body",body="payload",value=dict(pos=[0,0,0])),
                    dict(op="joint",body="linear",value=dict(range=[0,.15])),
                    dict(op="place",body="payload",anchor="disc",side="+x"),
                    dict(op="place",body="linear",anchor="deck",side="+z"),
                    dict(op="add_body",value=dict(id="base",parts=[])),
                    dict(op="goal",value=[.9]), dict(op="typo",body="base")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit_native(self.src, dict(ops=self.patch["ops"][:2]+[bad]))
            self.assertEqual(original,self.src)

    def test_relative_and_joint(self):
        ops = [dict(op="body",body="payload",value=dict(quat=[.5,.5,.5,.5])),
               dict(op="place",body="payload",anchor="deck",side="-x",gap=.015),
               dict(op="joint",body="linear",value=dict(range=[0,.15])),
               dict(op="goal",value=[.13])]
        doc, report = edit_native(self.src,dict(ops=ops))
        self.assertAlmostEqual(report["bounds"][-1][1][0],-.445)
        self.assertEqual(doc["task"]["goal"],[.13])


if __name__ == "__main__":
    unittest.main()
