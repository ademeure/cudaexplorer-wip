"""ktime: fully automated SASS timing (docs/KTIME_PLAN.md). The vocabulary is ktime.model;
import stages directly."""
from .model import (  # noqa: F401
    SCHEMA, KtimeError, Point, PlannedPoint, Home, KtimePlan,
)
