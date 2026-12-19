"""Use Isaac Lab's actual tensor managers without starting a Kit application."""

from types import SimpleNamespace
import torch
from isaaclab.managers import (
    RewardManager,
    RewardTermCfg,
    TerminationManager,
    TerminationTermCfg,
)

from isaaclab.managers import (
    ActionManager,
    ActionTerm,
    ActionTermCfg,
    ObservationManager,
    ObservationGroupCfg,
    ObservationTermCfg,
    EventManager,
    EventTermCfg,
    CurriculumManager,
    CurriculumTermCfg,
)


class Drive(ActionTerm):
    @property
    def action_dim(self):
        return self._asset.shape[1]

    @property
    def raw_actions(self):
        return self.raw

    @property
    def processed_actions(self):
        return self.processed

    def process_actions(self, actions):
        self.raw = actions
        self.processed = actions.clamp(self._env.lo, self._env.hi)

    def apply_actions(self):
        self._asset.copy_(self.processed)


def tracking_error(env):
    return (env.q - env.goal) / env.goal.abs().clamp_min(1e-6)


def reset_goal(env, env_ids):
    env.goal[env_ids] = env.target * env.level


def adjust(env, env_ids):
    rate = env.passed[env_ids].float().mean().item()
    env.level = min(1.0, max(0.25, env.level + (0.05 if rate >= 0.8 else -0.05)))
    return env.level


def distance(env):
    return -torch.linalg.vector_norm(env.error, dim=1)


def success(env):
    return env.error.abs().amax(dim=1) <= env.tolerance


class BatchTask:
    def __init__(self, count, goal, tolerance, device, dt, horizon, ctrl, bounds):
        self.num_envs = count
        self.device = device
        self.sim = SimpleNamespace(is_playing=lambda: True)
        self.step_dt = dt
        self.max_episode_length_s = dt * horizon
        self.target = torch.as_tensor(goal, device=device, dtype=torch.float32)
        self.goal = self.target.repeat(count, 1)
        self.q = torch.zeros_like(self.goal)
        self.scene = {"actuators": ctrl}
        self.lo, self.hi = torch.as_tensor(bounds, device=device, dtype=torch.float32).T
        self.level = 1.0
        self.actions = ActionManager(
            SimpleNamespace(
                drive=ActionTermCfg(class_type=Drive, asset_name="actuators")
            ),
            self,
        )
        group = ObservationGroupCfg()
        group.delta = ObservationTermCfg(func=tracking_error)
        self.observations = ObservationManager({"policy": group}, self)
        self.events = EventManager(
            {"goals": EventTermCfg(func=reset_goal, mode="reset")}, self
        )
        self.curriculum = CurriculumManager(
            {"level": CurriculumTermCfg(func=adjust)}, self
        )
        self.tolerance = tolerance
        self.rewards = RewardManager(
            {"tracking": RewardTermCfg(func=distance, weight=1.0)}, self
        )
        self.terms = TerminationManager(
            {"success": TerminationTermCfg(func=success)}, self
        )

    def start(self, commands):
        self.events.apply(mode="reset", global_env_step_count=0)
        self.actions.process_action(commands)
        self.actions.apply_action()

    def finish(self, passed):
        self.passed = passed
        self.curriculum.compute()
        return self.level

    def evaluate(self, q):
        self.q = q
        self.error = self.observations.compute()["policy"]
        return self.rewards.compute(self.step_dt).clone(), self.terms.compute().clone()
