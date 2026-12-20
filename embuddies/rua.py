"""RUA branch arbitration adapted from the shared online_branch controller."""

from time import monotonic_ns
from math import isfinite
from dataclasses import asdict


def _predict(branches, plans):
    start = monotonic_ns()
    outcomes = branches.rollout(plans, len(plans[0]))
    return start, monotonic_ns(), outcomes


def advance(world, pool, prefix, tails, score, ttl=10.0, *, on_prefix=None):
    if (
        not prefix
        or not tails
        or not tails[0]
        or any(len(seq) != len(tails[0]) for seq in tails)
    ):
        raise ValueError("expected a nonempty prefix and equal length continuations")
    if not isfinite(ttl) or ttl <= 0:
        raise ValueError("invalid candidate lifetime")
    if world.backend == "rust":
        return _native_advance(world, prefix, tails, score, ttl, on_prefix)
    with world.lock:
        base = world.observe()
        snapshot = world.snapshot()
    deadline = base.timestamp_ns + int(ttl * 1e9)
    branches = world.branch(snapshot, len(tails))
    future = pool.submit(_predict, branches, [prefix + tail for tail in tails])
    ticks = []
    for i, ctrl in enumerate(prefix):
        ticks.append(world.step(ctrl, epoch=base.epoch, until=base.tick + i))
    if on_prefix is not None:
        on_prefix(ticks[-1], prefix[-1])
    started, finished, outcomes = future.result()
    ranked = [dict(**asdict(o), score=score(o.qpos)) for o in outcomes]
    if any(not isfinite(o["score"]) for o in ranked):
        raise ValueError("non-finite branch outcome")
    choice = min(ranked, key=lambda o: o["score"])["index"]
    boundary = base.tick + len(prefix)
    with world.lock:
        now = world.observe()
        if (
            now.epoch != base.epoch
            or now.tick != boundary
            or monotonic_ns() >= deadline
        ):
            raise ValueError("stale branch decision")
        obs = world.step(tails[choice][0], epoch=base.epoch, until=boundary)
    return dict(
        epoch=base.epoch,
        base_tick=base.tick,
        commit_tick=obs.tick,
        selected=choice,
        rollout_ms=(finished - started) / 1e6,
        steps_during_rollout=sum(started <= o.timestamp_ns <= finished for o in ticks),
        outcomes=ranked,
    )


def _native_advance(world, prefix, tails, score, ttl, on_prefix):
    count = len(prefix)
    last = list(prefix[-1])
    with world.lock:
        base = world.observe()
        decision = world.predict(prefix, tails, ttl=ttl)
    with decision:
        for _ in range(count):
            boundary = decision.step()
        if on_prefix is not None:
            on_prefix(boundary, last)
        ranked = [dict(**asdict(o), score=score(o.qpos)) for o in decision.results()]
        if any(not isfinite(o["score"]) for o in ranked):
            raise ValueError("non-finite branch outcome")
        choice = min(ranked, key=lambda o: o["score"])["index"]
        obs = decision.commit(choice)
        return dict(epoch=base.epoch, base_tick=base.tick, commit_tick=obs.tick,
                    selected=choice, rollout_ms=decision.rollout_ms,
                    steps_during_rollout=decision.steps_during_rollout,
                    workers=decision.workers, shared_prefix_steps=count,
                    runtime="rust", outcomes=ranked)
