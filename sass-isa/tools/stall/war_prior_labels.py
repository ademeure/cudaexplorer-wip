"""Previous pipe labels required by the scheduler."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "war_prior_labels.json")
_TABLE = None


def prior_label(arch, root):
    """``root``'s prior pipe label on ``arch`` where a relabel moved it, else None."""
    global _TABLE
    if _TABLE is None:
        with open(PATH) as f:
            _TABLE = json.load(f)["archs"]
    return _TABLE.get(arch, {}).get(root)
