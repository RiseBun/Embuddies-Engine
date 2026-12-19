"""CUDA-resident counterpart of robot.Reach. Run in the isolated Warp environment."""

import torch
import warp as wp
import mujoco_warp as mw
import mujoco as mj
from .robot import Robot


class WarpReach:
    def __init__(self, path, n, decimation=10):
        if not 1 <= n <= 1024 or not 1 <= decimation <= 100:
            raise ValueError("batch/decimation")
        self.robot = r = Robot(path)
        m = r.model
        if len(r.joints) != m.nu:
            raise ValueError("require scalar position drives")
        self.n = n
        wp.init()
        wp.set_device("cuda:0")
        self.stream = wp.stream_from_torch(torch.cuda.current_stream())
        self.q, self.v = [
            torch.tensor(v, device="cuda", dtype=torch.long)
            for v in zip(*r.joints.values())
        ]
        self.center = torch.tensor(
            (r.high + r.low) / 2, device="cuda", dtype=torch.float32
        )
        self.scale = torch.tensor(
            (r.high - r.low) / 2, device="cuda", dtype=torch.float32
        )
        with wp.ScopedStream(self.stream):
            self.wm = mw.put_model(m)
            self.wd = mw.put_data(m, mj.MjData(m), nworld=n, nconmax=128, njmax=512)
            self.ctrl = wp.to_torch(self.wd.ctrl)
            self.qpos = wp.to_torch(self.wd.qpos)
            self.qvel = wp.to_torch(self.wd.qvel)
            mw.step(self.wm, self.wd)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                for _ in range(decimation):
                    mw.step(self.wm, self.wd)
            self.graph = cap.graph

    def obs(self):
        q = (self.qpos.index_select(1, self.q) - self.center) / self.scale
        v = 0.1 * self.qvel.index_select(1, self.v) / self.scale
        return torch.cat([q, v, self.goal], dim=1)

    def reset(self, goals):
        self.goal = torch.as_tensor(goals, dtype=torch.float32, device="cuda")
        if self.goal.shape != self.ctrl.shape or not (self.goal.abs() <= 1).all():
            raise ValueError("invalid targets")
        with wp.ScopedStream(self.stream):
            mw.reset_data(self.wm, self.wd)
        return self.obs()

    def step(self, u):
        if u.shape != self.ctrl.shape:
            raise ValueError("batch dimension")
        self.ctrl.copy_(self.center + u.clamp(-1, 1) * self.scale)
        with wp.ScopedStream(self.stream):
            wp.capture_launch(self.graph)
        x = self.obs()
        q, v, g = x.chunk(3, dim=1)
        return (
            x,
            -((q - g).square() + 0.02 * v.square()).mean(1),
            (q - g).abs().amax(1) < 0.1,
        )

    def close(self):
        wp.synchronize()
        self.graph = None
