"""Make a KernelBox request, or check its reply. Only cx.py contacts a server."""
import argparse
import json
from pathlib import Path
import sys


FACTORS = (2, 3)


def request():
    source = Path(__file__).with_name("scale.json").read_text(encoding="utf-8")
    items = []
    for factor in FACTORS:
        case = json.loads(source)
        # Wait for the batch, and leave out compiler listings for this calculation.
        for option in ("wait_s", "compact", "return_compiled"):
            del case[option]
        case["plan"]["steps"][0]["params"][1]["value"] = factor
        items.append(case)
    return {"items": items, "priority": "background", "wait_s": 30}


def check(reply):
    if reply.get("pending"):
        raise ValueError("The batch is still running. Collect batch_result using its submission_id.")
    results = reply.get("results")
    if not reply.get("ok") or not isinstance(results, list) or len(results) != len(FACTORS):
        raise ValueError("Expected two successful batch results. See the original reply.")
    for factor, item in zip(FACTORS, results):
        expected = [factor * i for i in range(16)]
        if not item.get("ok") or item["outputs"][0]["values"] != expected:
            raise ValueError(f"Unexpected result for factor {factor}. Expected {expected}.")
        print(f"{factor} × i passed for all 16 elements. Last value {expected[-1]}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read the JSON reply on stdin.")
    if parser.parse_args().check:
        try:
            check(json.load(sys.stdin))
        except (ValueError, AttributeError, KeyError, IndexError, TypeError) as exc:
            sys.exit(f"Could not verify the batch. {exc}")
    else:
        print(json.dumps(request(), indent=2))
