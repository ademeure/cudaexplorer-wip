"""Client-side stress validator for KernelBox's opt-in below-contract mode: runs a candidate
against a reference bitwise across an occupancy/noise matrix through the MCP boundary and
returns a fail-closed record. Any posture validates; the caller labels it and says whether it is
below contract. Entry points: :func:`validate.validate`, :func:`shapes.plan_shapes`,
:mod:`plan`, :func:`ultrasafe.ultrasafe`, :func:`record.build_record`. CLI: ``python -m
kernelbox.stress {validate,controls,ultrasafe}`` (docs/STRESS.md)."""
from __future__ import annotations

from . import plan, record, shapes, ultrasafe, validate

__all__ = ["plan", "record", "shapes", "ultrasafe", "validate"]
