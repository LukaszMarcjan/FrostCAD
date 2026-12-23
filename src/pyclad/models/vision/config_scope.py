"""Scope one ``--config-json`` to the expert type being built.

Additive module. A mixed pool passes a single config to every expert, and
``build_model_config`` rejects fields a model's config does not declare. UCAD's
``structure_mode`` and ``sam_checkpoint`` are unknown to PaDiM, so the flat form
crashed the first PaDiM expert of any pool that also held UCAD - including the
existing ``submit_allocation_axis.sh``, whose ``padim,ucad`` job could never
have completed.

Two forms are accepted:

* **flat** ``{"batch_size": 8}`` - the original meaning, delivered to every
  expert unchanged;
* **per type** ``{"ucad": {"structure_mode": "sam", ...}}`` - each block reaches
  only the type it names, and a type with no block receives no override.

A config mixing both forms is refused, because deciding which experts should
receive the flat half would be a guess.
"""

from __future__ import annotations

import json
from typing import Iterable, List, Optional


def scope_config_json(
    raw: Optional[str], model_name: str, known_types: Iterable[str]
) -> Optional[str]:
    """Return the config-json string that ``model_name`` should be built with."""
    if not raw:
        return raw
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or not parsed:
        return raw

    types = set(known_types)
    per_type = [k for k, v in parsed.items() if k in types and isinstance(v, dict)]
    if not per_type:
        return raw
    if len(per_type) != len(parsed):
        flat = sorted(set(parsed) - set(per_type))
        raise ValueError(
            "config-json mixes per-type blocks "
            f"{sorted(per_type)} with flat fields {flat}; use one form or the other."
        )
    block = parsed.get(model_name)
    return None if block is None else json.dumps(block)


__all__: List[str] = ["scope_config_json"]
