"""EUA's bounded scene tool and the editable mechanism it constructs."""

import json, math, urllib.request, re
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal
import numpy as np


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    shape: Literal["box", "sphere", "cylinder"]
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    size: float = Field(ge=0.025, le=0.13)
    x: float = Field(ge=-0.5, le=0.5)
    y: float = Field(ge=-0.35, le=0.35)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=32)
    joints: int = Field(ge=2, le=6)
    length: float = Field(ge=0.12, le=0.26)
    paint: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    goal: list[float] = Field(min_length=2, max_length=6)
    items: list[Item] = Field(max_length=8)

    @model_validator(mode="after")
    def check(self):
        if len(self.goal) != self.joints or max(map(abs, self.goal)) > 0.75:
            raise ValueError("one goal per joint within ±0.75 rad")
        for i, a in enumerate(self.items):
            for b in self.items[:i]:
                if math.hypot(a.x - b.x, a.y - b.y) < (a.size + b.size) * 0.71:
                    raise ValueError("separate tabletop shapes")
            if math.hypot(a.x + 0.22, a.y) < 0.12 + a.size * 0.71:
                raise ValueError("keep base clear")
        return self


DEFAULT = dict(
    name="桌面操作台",
    joints=3,
    length=0.235,
    paint="#FDA33F",
    goal=[0.44, 0.26, -0.48],
    items=[
        dict(shape="cylinder", size=0.088, x=0.24, y=0.17, color="#45C7AA"),
        dict(shape="box", size=0.095, x=0.35, y=-0.09, color="#779FFB"),
        dict(shape="box", size=0.062, x=0.17, y=-0.23, color="#F16D51"),
    ],
)


def rgba(hexcode):
    return [int(hexcode[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0]


def design(plan):
    p = Plan.model_validate(plan)
    accent = rgba(p.paint)
    gray = [0.16, 0.19, 0.25, 1]
    light = [0.86, 0.89, 0.94, 1]

    def box(key, dimensions, pos, paint):
        return dict(id=key, kind="box", size=dimensions, pos=pos, rgba=paint)

    def disc(key, r, h, pos, color, side=False):
        return dict(
            id=key,
            kind="cylinder",
            radius=r,
            height=h,
            pos=pos,
            rgba=color,
            quat=[2**-0.5, 2**-0.5, 0, 0] if side else [1, 0, 0, 0],
        )

    top = 0.08
    bodies = [
        dict(
            id="table",
            parts=[
                box(
                    "surface", [1.22, 0.88, 0.07], [0, 0, 0.045], [0.48, 0.54, 0.63, 1]
                ),
                box("plinth", [1.19, 0.85, 0.01], [0, 0, 0.005], gray),
            ],
        ),
        dict(
            id="base",
            pos=[-0.22, 0, top],
            parts=[
                disc("mount", 0.11, 0.029, [0, 0, 0.0145], gray),
                disc("drive", 0.084, 0.066, [0, 0, 0.062], light),
            ],
        ),
    ]
    for i in range(p.joints):
        pos = [0, 0, 0.100] if not i else ([0, 0, 0.13] if i == 1 else [p.length, 0, 0])
        a = [0, -1.03, 1.65, -0.65, 0.4, -0.35][i]
        if i == 0:
            parts = [
                disc("ring", 0.081, 0.024, [0, 0, 0.012], accent),
                disc("tower", 0.059, 0.101, [0, 0, 0.075], light),
            ]
        else:
            parts = [
                disc(f"hub{i}", 0.053, 0.098, [0, 0, 0], gray, True),
                disc(f"cover{i}", 0.039, 0.008, [0, -0.053, 0], accent, True),
                disc(f"bolt{i}", 0.016, 0.008, [0, -0.061, 0], gray, True),
                box(
                    f"beam{i}",
                    [p.length - 0.06, 0.067, 0.065],
                    [p.length * 0.5, 0, 0],
                    light,
                ),
                box(
                    f"strip{i}",
                    [p.length - 0.096, 0.006, 0.021],
                    [p.length * 0.5, -0.036, 0],
                    accent,
                ),
            ]
        if i == p.joints - 1:
            parts.append(
                box("wrist", [0.046, 0.094, 0.064], [p.length - 0.01, 0, 0], gray)
            )
            for s in [-1, 1]:
                parts.append(
                    box(
                        "left" if s < 0 else "right",
                        [0.075, 0.014, 0.035],
                        [p.length + 0.05, s * 0.036, 0],
                        accent,
                    )
                )
        bodies.append(
            dict(
                id=f"axis{i+1}",
                parent="base" if not i else f"axis{i}",
                pos=pos,
                quat=[math.cos(a / 2), 0, math.sin(a / 2), 0],
                gravcomp=1.0,
                joint=dict(
                    type="hinge",
                    axis=[0, 0, 1] if i == 0 else [0, 1, 0],
                    range=[-1.0, 1.0],
                    kp=65,
                    damping=4.0,
                    armature=0.065,
                ),
                parts=parts,
            )
        )
    for i, obj in enumerate(p.items):
        s = obj.size
        part = dict(id=f"shape{i}", kind=obj.shape, rgba=rgba(obj.color))
        if obj.shape == "box":
            part["size"] = [s] * 3
        else:
            part["radius"] = s / 2
            if obj.shape == "cylinder":
                part["height"] = s
        bodies.append(
            dict(
                id=f"item{i}",
                pos=[obj.x, obj.y, top + s / 2 + 0.001],
                parts=[part],
                joint=dict(type="free"),
            )
        )
    return dict(
        name=p.name,
        analytic_collisions=True,
        bodies=bodies,
        task=dict(goal=p.goal, tolerance=0.1, horizon=100),
        camera=[0.85, -1.3, 1.0],
        axes=[0.84, 0.54, 0, -0.24, 0.38, 0.89],
    )


def request_plan(prompt, current, endpoint, model, *, operation=False):
    """No shell, script, filename or URL tools. The model may only fill a plan."""
    instruction = """You are EUA, an embodied scene design agent. Return ONLY a JSON object for a tabletop robot joint tracking experiment, with a short Chinese name, joints 2..6, link length .12..26 meters (maximum 0.26), paint in #RRGGBB, goal list exactly joints radian numbers each in [-0.75,0.75], and items (0..8) each with shape box/sphere/cylinder, color #RRGGBB, size .025 to .13, x [-.5,.5], y [-.35,.35] meters. Place objects at least .2 m apart, .23m away from base (-.22,0). Only joint tracking is implemented. Do not claim grasping or arbitrary skills. Use current design for unspecified fields. Do not output code."""
    if operation:
        instruction = OPERATION_HINT
    messages = [
        dict(role="system", content=instruction),
        dict(
            role="user", content=json.dumps(current, ensure_ascii=False) + "\n" + prompt
        ),
    ]
    for attempt in range(2):
        payload = dict(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=850,
            chat_template_kwargs={"enable_thinking": False},
            response_format={"type": "json_object"},
        )
        req = urllib.request.Request(
            endpoint + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=65) as res:
            content = json.load(res)["choices"][0]["message"]["content"]
        try:
            if operation:
                plan = OperationPlan.model_validate_json(content)
                check_displacement(prompt, plan)
                return plan.model_dump()
            return Plan.model_validate_json(content).model_dump()
        except ValueError as exc:
            if attempt:
                raise
            messages.extend(
                [
                    dict(role="assistant", content=content or ""),
                    dict(
                        role="user",
                        content="Correct validation error: " + str(exc)[:360],
                    ),
                ]
            )


class OperationPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["reach", "push", "grasp", "lift", "place", "open"]
    name: str = Field(min_length=1, max_length=48)
    shape: Literal["box", "sphere", "cylinder"]
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    size: float = Field(ge=0.03, le=0.074)
    density: float = Field(ge=100, le=2200)
    friction: float = Field(ge=0.1, le=2.0)
    x: float = Field(ge=0.38, le=0.49)
    y: float = Field(ge=-0.16, le=0.08)
    dx: float = Field(ge=-0.2, le=0.2)
    dy: float = Field(ge=-0.2, le=0.2)

    @model_validator(mode="after")
    def check(self):
        if self.kind in ("push", "place") and (
            math.hypot(self.dx, self.dy) < 0.06
            or not 0.30 <= self.x + self.dx <= 0.59
            or abs(self.y + self.dy) > 0.25
        ):
            raise ValueError("destination must be 6 cm away or more and on workbench")
        return self

    def scene(self):
        from .manip import cell, obj

        part = obj(self.shape, self.size, rgba(self.color), self.density, self.friction)
        out = cell(
            self.kind, [part], [self.x, self.y], [self.x + self.dx, self.y + self.dy]
        )
        if self.kind == "open":
            for p in out["bodies"][-1]["parts"]:
                p.update(friction=self.friction, density=self.density)
            out["bodies"][-1]["parts"][0]["rgba"] = rgba(self.color)
        out["name"] = self.name
        return out


OPERATION_HINT = """Design a physical Panda manipulation experiment. Return only the following JSON fields. kind must be reach (tool center to object), push (along surface), grasp (two fingers), lift (raise 7.5 cm), place (pick, carry, release at destination), open (passive sliding drawer, size and shape ignored). Provide a short Chinese name. Fields: name, kind, shape (box/sphere/cylinder), size (.030 to .074 meters), color (#RRGGBB), density (100..2200 kg/m3), friction (0.1..2), x (0.38 to 0.49 meters, e.g. 0.43), y (-.16..+.08 meters), dx and dy (goal displacement meters). Default x=.43,y=-.07,size=.045,density=480,friction=.85. For place use dx=0,dy=.15 by default. For push use dx=.10,dy=0 by default. For open use dx=-.105,dy=0. Coordinates: left = negative x, right = positive x, forward = positive y, backward = negative y. Preserve specified distances, adjust start within bounds when unspecified. A 15 cm left displacement is dx=-0.15, so choose x at least 0.45. Destination (x+dx,y+dy) must be on workbench [.30,.59] by [-.25,.25], distance .06 m or more for push and place. No programs or paths."""


def quantity(text):
    factor = {"十": 10, "百": 100}
    if not any(k in text for k in "一二三四五六七八九十百零两"):
        return float(text)
    total = 0
    digit = None
    for c in text.replace("两", "二"):
        if c in factor:
            total += (digit or 1) * factor[c]
            digit = None
        else:
            digit = "零一二三四五六七八九".index(c)
    return total + (digit or 0)


def check_displacement(prompt, plan):
    """Reject a silently shortened metric displacement in supported command forms."""
    units = {
        "厘米": 0.01,
        "公分": 0.01,
        "毫米": 0.001,
        "米": 1.0,
        "cm": 0.01,
        "mm": 0.001,
        "m": 1.0,
    }
    for side, value, unit in re.findall(
        r"(左|右|前|后|left|right|forward|backward)(?:侧|方)?\s*(?:移动|推移|移动到|推|平移|移|拖动|搬运|by)?\s*([0-9]+(?:\.[0-9]+)?|[一二三四五六七八九十百零两]+)\s*(厘米|公分|毫米|米|cm|mm|m)",
        prompt.lower(),
    ):
        dist = quantity(value) * units[unit]
        axis = "dx" if side in ("左", "右", "left", "right") else "dy"
        signed = -dist if side in ("左", "后", "left", "backward") else dist
        if (
            plan.kind not in ("place", "push")
            or abs(getattr(plan, axis) - signed) > 1e-6
        ):
            raise ValueError(
                f"Required {axis}={signed:.6f} m. Adjust start if unspecified. Do not shorten the command."
            )
