"""units.toml, read once: the repository's units, where each one's tests live and how its legs are sized.

Every reader of units.toml in testing/ and scripts/ goes through here, so the field defaults live in one place
(units.toml's header documents the fields)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("cpu", "corpus", "gpu", "modal", "browser")
DEFAULT_TIERS = ("cpu",)
#: GB of memory a worker is charged when its unit names no figure
DEFAULT_GB_PER_WORKER = 5.0


@dataclass(frozen=True)
class Unit:
    name: str
    path: str                     # repo-relative directory, "." for the root unit
    kind: str
    summary: str = ""
    guide: str = ""
    depends: tuple = ()
    tests: tuple = ()             # repo-relative test folders or files, all under extra-tests/
    pythonpath: tuple = ()
    cwd: str = "."
    tiers: tuple = DEFAULT_TIERS
    must_select: tuple = ()       # tiers whose leg is red when it selects no test
    cargo: tuple = ()
    requires: tuple = ()          # Python modules the unit's tests need beyond the runner's own environment
    timing: dict = field(default_factory=dict)
    gb_per_worker_by_tier: object = DEFAULT_GB_PER_WORKER
    gb_leg_min_by_tier: object = 0.0
    jobs: dict = field(default_factory=dict)

    def gb_per_worker(self, tier: str) -> float:
        return float(_by_tier(self.gb_per_worker_by_tier, tier, DEFAULT_GB_PER_WORKER))

    def gb_leg_min(self, tier: str) -> float:
        return float(_by_tier(self.gb_leg_min_by_tier, tier, 0.0))

    def max_jobs(self, tier: str, cores: int) -> int | None:
        """The most workers a leg of ``tier`` may use: units.toml `jobs`, "cores/K" or a number, else None."""
        value = self.jobs.get(tier)
        if value is None:
            return None
        if isinstance(value, str) and value.startswith("cores/"):
            return max(1, cores // int(value.split("/", 1)[1]))
        return max(1, int(value))

    def test_paths(self, root: Path | None = None) -> list[str]:
        """The unit's test folders and files that exist in this checkout."""
        root = root or ROOT
        return [t for t in self.tests if (root / t).exists()]


def _by_tier(value, tier: str, default: float):
    if isinstance(value, dict):
        return value.get(tier, default)
    return value


def document(root: Path | None = None) -> dict:
    return tomllib.loads(((root or ROOT) / "units.toml").read_text())


def load(root: Path | None = None) -> list[Unit]:
    units = []
    for row in document(root).get("unit", []):
        units.append(Unit(
            name=row["name"], path=row["path"].rstrip("/") or ".", kind=row["kind"],
            summary=row.get("summary", ""), guide=row.get("guide", ""),
            depends=tuple(row.get("depends", ())), tests=tuple(t.rstrip("/") for t in row.get("tests", ())),
            pythonpath=tuple(row.get("pythonpath", ())), cwd=row.get("cwd", "."),
            tiers=tuple(row.get("tiers", DEFAULT_TIERS)), must_select=tuple(row.get("must_select", ())),
            cargo=tuple(row.get("cargo", ())),
            requires=tuple(row.get("requires", ())),
            timing=dict(row.get("timing", {})),
            gb_per_worker_by_tier=row.get("gb_per_worker", DEFAULT_GB_PER_WORKER),
            gb_leg_min_by_tier=row.get("gb_leg_min", 0.0), jobs=dict(row.get("jobs", {}))))
    return units


def by_name(units: list[Unit]) -> dict[str, Unit]:
    return {u.name: u for u in units}


def _holds(prefix: str, path: str) -> bool:
    return prefix in (".", "") or path == prefix or path.startswith(prefix + "/")


def owner(units: list[Unit], path: str) -> Unit | None:
    """The unit a repo-relative file belongs to: the one whose `tests` entry holds it, else the one with the
    longest `path` that holds it (the root unit, path ".", holds every other file)."""
    best, best_len = None, -1
    for u in units:
        for prefix in (*u.tests, u.path):
            n = 0 if prefix == "." else len(prefix)
            if _holds(prefix, path) and n > best_len:
                best, best_len = u, n
    return best


def test_owner(units: list[Unit], path: str) -> Unit | None:
    """The unit whose `tests` entry holds the repo-relative ``path``, or None."""
    for u in units:
        if any(_holds(t, path) for t in u.tests):
            return u
    return None
