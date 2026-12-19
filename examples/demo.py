"""Two independent drives and a passive rigid body. No asset downloads."""


def demo():
    def box(key, size, pos):
        return dict(id=key, kind="box", size=size, pos=pos)

    return dict(
        bodies=[
            dict(
                id="slide",
                pos=[-0.23, 0, 0.18],
                joint=dict(
                    type="slide", axis=[0, -1, 0], range=[0, 0.16], kp=120, damping=24
                ),
                parts=[
                    box("panel", [0.26, 0.035, 0.16], [0, 0, 0]),
                    dict(
                        id="rail",
                        kind="sweep",
                        profile=[
                            [-0.052, -0.01],
                            [0.052, -0.01],
                            [0.052, 0.01],
                            [-0.052, 0.01],
                        ],
                        path=[[0, -0.04, -0.01], [0, -0.046, 0], [0, -0.04, 0.01]],
                        rgba=[0.9, 0.4, 0.1, 1],
                    ),
                    box("stem", [0.04, 0.026, 0.02], [0, -0.028, 0]),
                ],
            ),
            dict(
                id="door",
                pos=[0.06, 0, 0.06],
                joint=dict(
                    type="hinge", axis=[0, 0, -1], range=[0, 1.2], kp=6, damping=0.9
                ),
                parts=[box("leaf", [0.25, 0.025, 0.26], [0.125, 0, 0.13])],
            ),
            dict(
                id="block",
                pos=[0.45, 0.05, 0.13],
                joint=dict(type="free"),
                parts=[
                    dict(
                        id="peg",
                        kind="cylinder",
                        radius=0.033,
                        height=0.09,
                        rgba=[0.3, 0.8, 0.4, 1],
                    )
                ],
            ),
        ],
        variations=[
            dict(
                body="block",
                field="pos",
                min=[0.36, -0.12, 0.1],
                max=[0.46, 0.12, 0.18],
            ),
            dict(body="block", part="peg", field="density", min=450, max=850),
            dict(
                body="door",
                part="leaf",
                field="rgba",
                min=[0.2, 0.2, 0.2, 1],
                max=[0.9, 0.9, 0.9, 1],
            ),
        ],
        task=dict(goal=[0.12, 0.85], tolerance=0.06, horizon=85),
    )


if __name__ == "__main__":
    from embuddies.scene import compile_scene
    import sys

    compile_scene(demo(), sys.argv[1])
