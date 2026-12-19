# Independent articulated dynamics

`emb-dynamics` is a Rust-only library, with no build script, FFI or third-party
dependencies. Run `cargo test --locked -p emb-dynamics` without any simulator
installation. The full Python wheel still builds the optional-at-runtime
MuJoCo backend and needs 3.3.1 headers. Studio rendering and contact tasks
continue to require MuJoCo. Blender is a separate authoring bridge.

## Position tracking

```sh
python -m embuddies train runs/native --independent --worlds 32 --updates 10 --mode ppo
python -m embuddies train runs/bc --independent --worlds 8 --updates 5 --mode bc
python -m unittest discover -s tests -p test_dynamics.py
```

The independent path reads Engine JSON (including for --train and the legacy
--test-xml argument). Python computes composite mass properties for boxes,
cylinders and spheres. Rust integrates each fixed-base joint tree in SI units
using recursive acceleration bias, projected spatial inertia, dense Cholesky,
implicit joint damping and semi-implicit Euler. Each control interval commits
all worlds or none. The Python GIL is released during integration. Parallelism
is CPU-based even when training the policy on CUDA.

Use Studio's isolated joint option only for tracking. Loose props, collisions,
friction and contact forces are excluded. Joint stops use inelastic coordinate
clamping, not a coupled constraint solver. The regression disables contacts
on the reference model and stays clear of stops. Use the MuJoCo backend for
contact evaluation and Panda manipulation. No fallback occurs on unsupported
link shapes. The native ABI accepts one hinge or slide per moving body, at
most 64 ordered links and 256 worlds. Save Model + State together for replay.
