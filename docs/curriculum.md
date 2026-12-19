# Rust reach curriculum

Use the native Studio training distribution selector or run

    python -m embuddies train runs/adaptive --independent --curriculum --mode ppo --worlds 128 --updates 32 --device cpu

For resident CUDA training replace --independent --device cpu with
--cuda-physics --device cuda. Add --contacts for contact dynamics. Omit
--curriculum for fixed training. Reference MuJoCo and Warp tasks are unchanged.

Each model slot has an independent level L from 0 to 8. Worlds are grouped
round-robin. Starting at zero, the reset range for every normalized joint
is ±(0.3 + 0.4 L/8). A seeded counter sampler draws independent drive gain
1 ± 0.1 L/8 and bias ±0.025 L/8 per world and joint, constant for 32 steps.
Python applies the sampled calibration to normalized commands and clamps
them to [-1,1]. This models command calibration, not motor torque or mass.
BC uses teacher actions during training. PPO uses sampled actions.

The CPU and NVPTX paths share Rust reward and tolerance code. Reward is the
negative mean squared normalized joint error plus a speed penalty inside
the negation. Each rollout ends after 32 control intervals. Success means
every joint remained within 0.1 of the target on all five final steps.
All other episodes time out. This is a finite horizon without early reset.
On CUDA the course reads five boolean masks per rollout, not physics states.
A group advances one level at 80% success or above, drops one below 40%,
and otherwise holds. At the endpoints it saturates.

Evaluation always uses the same full-range nominal goals for the same seed
and world count. Stress tests reuse these goals with an independent fixed
maximum-range drive draw. The course never consumes evaluation outcomes.
The report stores group counts, history, held5, timeouts, and both evaluations.
Use scripts/verify_curriculum.py cpu results.json or replace cpu with cuda
to compare fixed and adaptive distributions and replay both checkpoints.
These are synthetic tracking checks and do not establish transfer to hardware.
