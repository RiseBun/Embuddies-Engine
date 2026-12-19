# Object-relative demonstration generation

Install the native wheel with h5py and NumPy. PyTorch is required for training.
Use an Engine fixed-base JSON or the MJCF subset supported by arm_import.
The link name must be an articulated body. For a tool offset supply point in
link coordinates in metres. The tool uses the link's orientation.

    python -m embuddies.mimic arm.json link7 runs/demo
    python -m embuddies.imitate arm.json link7 runs/demo --device cpu

The default is a synthetic reach with nine lateral variants. For recorded
poses use the Python API with row-major homogeneous transforms in metres.

    from embuddies.mimic import generate
    report = generate(scene, link, output, trajectory=world_from_tool,
                      reference=world_from_object, targets=new_object_poses,
                      point=(0, 0, 0), steps=10, workers=4)

Rust dispatches independent CPU workers with the GIL released. Batches preserve
target order and are capped at 32 workers and 32768 frames in aggregate.
Rust transforms every frame by target times inverse reference, computes a
6D damped Jacobian update with gravity bias, clamps each position drive and
steps the isolated articulation from home. Each path uses a single object
frame. Use rigid transforms, fixed-rate samples and an initially reachable
path. Success checks final distance and angle only. This does not verify
collision clearance, grasps or contact-rich subtasks.

The HDF5 data/demo_N groups contain pre-action obs/qpos, obs/eef_pose,
obs/goal, actions and terminal success/error attributes. Failed episodes
are retained and excluded from BC. The trainer checks the compiled model
fingerprint, splits successful episodes by alternating index, reloads bc.pt
and compares held-out final position error with holding home commands.
The action space is joint position in link order. Native inputs are q and
the flattened first three rows of the target pose. Use a fresh directory per
experiment to avoid mixing prior checkpoints with new data.

For the historical reference pipeline specify --backend isaaclab or
--backend numpy. Both use MuJoCo tracking and Isaac Lab dataset I/O.
Native files are Engine HDF5 and are not Isaac Lab EpisodeData archives.
