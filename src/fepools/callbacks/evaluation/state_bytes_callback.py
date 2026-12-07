"""Bytes a continual model keeps, measured after every training step.

Additive module. ``tracemalloc`` (MemoryUsageCallback) does not see torch tensors,
so it cannot compare methods whose state is mostly network weights (UCAD,
ReplayCAD, One-for-More) with methods whose state is mostly arrays (PaDiM,
PatchCore banks). This callback walks the model object and adds up every numpy
array and torch tensor it can reach, counting each object once.

The total includes frozen pretrained backbones. Backbone parameters are reported
separately (``backbone_bytes``: modules whose parameters all have
``requires_grad=False``) so the bytes kept *because of the stream* can be read
as ``total - backbone`` where that distinction applies.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from fepools.callbacks.callback import Callback
from fepools.output.output_writer import InfoProvider


def _walk(obj: Any, seen: set, depth: int, acc: Dict[str, int]) -> None:
    import torch

    if id(obj) in seen or depth > 10:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        acc["arrays"] += int(obj.nbytes)
        return
    if isinstance(obj, torch.Tensor):
        acc["tensors"] += int(obj.element_size() * obj.nelement())
        return
    if isinstance(obj, torch.nn.Module):
        params = list(obj.parameters())
        size = sum(int(t.element_size() * t.nelement()) for t in obj.state_dict().values())
        if params and not any(p.requires_grad for p in params):
            acc["frozen_modules"] += size
        else:
            acc["trainable_modules"] += size
        return
    if isinstance(obj, (list, tuple, set)):
        for x in obj:
            _walk(x, seen, depth + 1, acc)
        return
    if isinstance(obj, dict):
        for x in obj.values():
            _walk(x, seen, depth + 1, acc)
        return
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        for x in vars(obj).values():
            _walk(x, seen, depth + 1, acc)


def state_bytes(obj: Any) -> Dict[str, int]:
    acc = {"arrays": 0, "tensors": 0, "frozen_modules": 0, "trainable_modules": 0}
    _walk(obj, set(), 0, acc)
    acc["total"] = sum(acc.values())
    return acc


class StateBytesCallback(Callback, InfoProvider):
    """Records :func:`state_bytes` of the strategy after every training step."""

    def __init__(self, strategy: Any):
        self._strategy = strategy
        self._by_step: Dict[str, Dict[str, int]] = {}

    def after_training(self, *args, **kwargs):
        concept = kwargs.get("learned_concept", kwargs.get("concept"))
        key = getattr(concept, "name", None) or str(len(self._by_step))
        try:
            self._by_step[key] = state_bytes(self._strategy)
        except Exception as exc:  # measurement must never kill a run
            self._by_step[key] = {"error": repr(exc)}

    def info(self) -> Dict[str, Any]:
        return {"state_bytes_callback": {"bytes_after_step": self._by_step}}


__all__ = ["StateBytesCallback", "state_bytes"]
