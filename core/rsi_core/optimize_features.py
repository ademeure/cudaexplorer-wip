"""The one table of the order/register optimizer's switches (kerneltools ``sassedit.reschedule``).

The page's optimize menu, the command line (``kbox sass reschedule --no-<name>``) and the MCP (the
``features`` key of KernelScope's ``kbox_reschedule`` and ``inline_sass_optimize``) all read this table, so a
new step of the optimizer is one more row here and one more keyword in the engine. Stdlib only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

__all__ = ["Feature", "FEATURES", "defaults", "resolve", "describe", "search_categories"]


@dataclass(frozen=True)
class Feature:
    name: str       # the switch's key: the engine's keyword, the MCP's ``features`` key, the CLI's --no-<name>
    default: bool
    label: str      # the page's few words
    help: str       # one sentence for the hover, the CLI help and the MCP schema


FEATURES = (
    Feature("reorder", True, "reorder rows",
            "move independent instructions into the time spent waiting for earlier results. "
            "Turn this off to keep every row in place"),
    Feature("rename", True, "rename registers",
            "use a free register to break a false dependency. This can raise the register count and requires "
            "reordering"),
)

_BY_NAME = {f.name: f for f in FEATURES}


def defaults() -> Dict[str, bool]:
    """Every switch at its default."""
    return {f.name: f.default for f in FEATURES}


def resolve(asked: Optional[Mapping[str, object]]) -> Dict[str, bool]:
    """Every switch, each one ``asked`` names set to its value and the rest at their defaults. An unknown name
    or a value that is not a boolean is a ValueError that names the switches there are."""
    out = defaults()
    if asked is None:
        return out
    if not isinstance(asked, Mapping):
        raise ValueError("features must be an object of switches: " + ", ".join(sorted(_BY_NAME)))
    for key, value in asked.items():
        if key not in _BY_NAME:
            raise ValueError(f"unknown optimizer feature {key!r}; the switches are " + ", ".join(sorted(_BY_NAME)))
        if not isinstance(value, bool):
            raise ValueError(f"optimizer feature {key!r} must be true or false")
        out[key] = value
    return out


def describe() -> list:
    """The table as the page and ``/api/status`` read it."""
    return [{"name": f.name, "default": f.default, "label": f.label, "help": f.help} for f in FEATURES]


def search_categories(effort, categories, *, reorder, force, region, regcount, max_threads):
    """Validate the pane's search options and return the enabled local passes, if any."""
    if effort not in ("obvious", "fast", "balanced", "thorough"):
        raise ValueError("effort must be obvious, fast, balanced or thorough")
    if regcount is not None and (type(regcount) is not int or not 1 <= regcount <= 255):
        raise ValueError("regcount must be an integer in [1, 255]")
    if max_threads is not None and (regcount is not None or type(max_threads) is not int or not 1 <= max_threads <= 1024):
        raise ValueError("max_threads must be in [1, 1024] and cannot accompany regcount.")
    if effort != "obvious":
        if categories is not None:
            raise ValueError("categories are available only for obvious improvements")
        return None
    if force:
        raise ValueError("force conflicts with obvious improvements only")
    if categories is None:
        return ["latency", "banks"] if reorder else ["banks"]
    choices = ("latency", "banks", "scoreboards", "coalesce")
    if not isinstance(categories, list) or not categories or any(c not in choices for c in categories):
        raise ValueError("Choose one or more categories from " + ", ".join(choices))
    if not reorder and set(categories) & {"latency", "coalesce"}:
        raise ValueError("The latency and coalesce categories require instruction reordering.")
    if "coalesce" in categories and region is not None:
        raise ValueError("Select the whole kernel when categories include coalesce.")
    return categories
