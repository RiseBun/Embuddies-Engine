"""GPU-resident normalized tracking. The driver sees only Rust allocations."""
import json
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import torch
from ._native import Articulations, ContactBatch
from .dynamics import mechanism


class TensorReach:
    """Vectorized tracking on one CUDA device, with transactional masked resets.

    Input and result exchange arrays are private to this adapter. Every returned
    observation owns a snapshot and remains valid after the next step.
    """
    def __init__(self, paths, decimation=10, *, contacts=False, ordinal=0):
        if not paths or not 1 <= decimation <= 512:
            raise ValueError("expected a batch and 1..512 steps per action")
        self.device = torch.device("cuda", ordinal)
        self.n = len(paths)
        self.decimation = decimation
        self._lock = Lock()
        self._last = None
        self._ready = False
        scenes = {p: json.loads(Path(p).read_bytes()) for p in dict.fromkeys(paths)}
        specs = {p: mechanism(scene) for p,scene in scenes.items()}
        names,(dt,links) = specs[paths[0]]
        bounds = [j[-1] for j in links]
        if any(order!=names or h!=dt or [j[-1] for j in other]!=bounds
               for order,(h,other) in specs.values()):
            raise ValueError("incompatible tracking scenes")
        self.robot = SimpleNamespace(names=names,joints={k:(i,i) for i,k in enumerate(names)})
        self.q = range(len(names))
        if contacts:
            from .contact import compile_contact
            if len(scenes)!=1:
                raise ValueError("contacts require a shared training scene")
            scene=scenes[paths[0]]
            self.contact_response=scene.get("contact_response")
            self.collision_proxies=scene.get("collision_proxies",{})
            self.cylinder_proxy=scene.get("cylinder_proxy")
            keys,_,spec=compile_contact(scene)
            if keys!=names:
                raise ValueError("joint order mismatch")
            self._session=ContactBatch(*spec,1,1).resident(self.n,ordinal)
        else:
            index={k:i for i,k in enumerate(specs)}
            template=Articulations([spec for _,spec in specs.values()],1)
            self._session=template.resident(ordinal,[index[p] for p in paths])
        self.physics_device=self._session.stats()["device"]
        with torch.cuda.device(self.device):
            self._owners=self._session.exchange()
            self._input,self._output=[torch.as_tensor(a,device=self.device) for a in self._owners]
            for owner,t in zip(self._owners,(self._input,self._output)):
                if t.data_ptr()!=owner.__cuda_array_interface__["data"][0]:
                    raise RuntimeError("CUDA tensor import made a copy")

    @torch.no_grad()
    def _advance(self, values, steps, mask=None):
        with self._lock, torch.cuda.device(self.device):
            if self._session is None:
                raise RuntimeError("environment closed")
            if not self._ready and (steps or mask is not None):
                raise RuntimeError("full reset required first")
            stream=torch.cuda.current_stream(self.device)
            if self._last is not None and self._last != stream:
                stream.wait_stream(self._last)
            x=torch.as_tensor(values,dtype=torch.float32,device=self.device)
            if x.shape!=(self.n,len(self.q)):
                raise ValueError("expected normalized [world,joint] values")
            if mask is not None:
                mask=torch.as_tensor(mask,device=self.device)
                if mask.shape!=(self.n,) or mask.dtype!=torch.bool:
                    raise ValueError("expected boolean mask [world]")
            self._input[:,:-1].copy_(x)
            if mask is None:
                self._input[:,-1].fill_(1)
            else:
                self._input[:,-1].copy_(mask)
            # Synchronize the producer, including non-default policy streams.
            # Rust returns after reading the four-byte batch validation flag.
            stream.synchronize()
            self._session.advance(steps)
            self._ready=True
            self._last=stream
            result=self._output.clone()
            return result[:,:-2], result[:,-2], result[:,-1].bool()

    def reset(self, goals, *, mask=None):
        return self._advance(goals,0,mask)[0]

    def step(self, actions):
        return self._advance(actions,self.decimation)

    def stats(self):
        return self._session.stats()

    def close(self):
        with self._lock:
            if self._last is not None:
                self._last.synchronize()
            self._input=self._output=self._owners=self._session=None
            self._last=None
