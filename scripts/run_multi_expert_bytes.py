"""run_multi_expert_v2.py with byte accounting of the pool's state.

Additive wrapper; run_multi_expert_v2.py is not modified. It accepts exactly the
same arguments and adds one callback (StateBytesCallback) after the original
ones, so the output JSON gains a ``state_bytes_callback`` block.

Main use: a single continual method run standalone in the journal protocol,
as a one-member pool that always updates its member:

    --expert-types ucad --dynamic-growth --growth-threshold 1e9

(the first task builds the member, every later task updates it with the
method's own continual strategy; routing is trivial with one member).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

from fepools.callbacks.evaluation.state_bytes_callback import StateBytesCallback

_path = pathlib.Path(__file__).with_name("run_multi_expert_v2.py")
_spec = importlib.util.spec_from_file_location("fepools_run_multi_expert_v2_bytes", _path)
_ME = importlib.util.module_from_spec(_spec)
sys.modules["fepools_run_multi_expert_v2_bytes"] = _ME
_spec.loader.exec_module(_ME)

_original_build_callbacks = _ME.build_callbacks


def _build_callbacks_with_bytes(args, dataset, strategy, *rest, **kwargs):
    callbacks = _original_build_callbacks(args, dataset, strategy, *rest, **kwargs)
    callbacks.append(StateBytesCallback(strategy))
    return callbacks


_ME.build_callbacks = _build_callbacks_with_bytes

if __name__ == "__main__":
    _ME.main()
