#!/usr/bin/env python3
"""Optional fast-LLM assist for the lenient assembler — RE-RANK ONLY.

A layer above tools/suggest.py, off unless SASS_SUGGEST_LLM is truthy (never imported otherwise).
The model may reorder and annotate the deterministic suggestions, never add, edit or resurrect one:
every returned id must be the engine's, at most once, or LLMContractError keeps the deterministic
order and the breach is noted (oracle verification alone decides what bytes mean). The model call is
a stub: SASS_SUGGEST_LLM_CMD gets the context pack as JSON on stdin and prints the response; none
configured is an identity re-rank (`mode: "stub"`), no network.

Response: {"order": [<id>, ...] (a subset-permutation), "notes": {"<id>": "<prose>"} (optional)}.
The context pack holds the failing input, the refusal reasons and each candidate, never the schema.
"""
from __future__ import annotations

import json
import os
import re
import selectors
import subprocess
import time

ENABLE_ENV = "SASS_SUGGEST_LLM"
CMD_ENV = "SASS_SUGGEST_LLM_CMD"
_TIMEOUT_S = 8.0
_MAX_NOTE = 400
_MAX_RESPONSE = 256 * 1024
# Notes must not be copy-pasteable as an instruction the engine seemingly verified.
_SASS_SHAPE = re.compile(
    # <MNEMONIC>[.mods] plus an operand, or any terminator (`NOP;`, `BRA 16;`).
    r"\b[A-Z][A-Z0-9]{1,15}(?:\.[A-Za-z0-9_?]+)*"
    r"(?:\s*;|\s+(?:@?!?U?[PR]|\[|-?\d|-?0[xX]))")


class LLMContractError(ValueError):
    """The model's response stepped outside re-rank/annotate."""


def enabled() -> bool:
    return (os.environ.get(ENABLE_ENV) or "").strip().lower() in (
        "1", "true", "yes", "on")


def context_pack(payload: dict) -> dict:
    """The few-KB, schema-free view of one refusal the model is shown."""
    return {
        "input": payload.get("input"),
        "arch": payload.get("arch"),
        "strict_error": payload.get("strict_error"),
        "reasons": payload.get("reasons"),
        "suggestions": [
            {"id": s["id"], "text": s["text"], "family": s["family"],
             "edits": s["edits"], "verify": s["verify"]}
            for s in payload.get("suggestions") or []],
        "task": ("Rank these oracle-verified repair candidates by how likely "
                 "each is what the author MEANT. Respond with JSON "
                 '{"order": [ids], "notes": {id: short_reason}}. You may '
                 "drop ids, never add any."),
    }


class _ExchangeTimeout(Exception):
    """The deadline expired mid-exchange."""


class _ExchangeTooBig(Exception):
    """The child exceeded the response cap."""


def _exchange(proc, payload: bytes, deadline: float):
    """Send `payload` and read a bounded response, all on one deadline: a blocking read(n) waits for
    EOF or n bytes, so a quiet live child would block forever (stdin and stderr alike). All three
    pipes run non-blocking in one selectors loop (a reader thread would deadlock on the buffer
    lock at cleanup); reads stay bounded to _MAX_RESPONSE + 1."""
    out = bytearray()
    err = bytearray()
    sent = 0
    in_fd = proc.stdin.fileno()
    out_fd = proc.stdout.fileno()
    err_fd = proc.stderr.fileno()
    for fd in (in_fd, out_fd, err_fd):
        os.set_blocking(fd, False)
    sel = selectors.DefaultSelector()
    sel.register(in_fd, selectors.EVENT_WRITE)
    sel.register(out_fd, selectors.EVENT_READ)
    sel.register(err_fd, selectors.EVENT_READ)
    try:
        # Drain both pipes to EOF: a child that closes stdout then floods stderr would otherwise
        # time out.
        while out_fd is not None or err_fd is not None:
            if out_fd is None and proc.poll() is not None:
                # Complete and the child gone: an orphan holding stderr cannot block it.
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _ExchangeTimeout()
            events = sel.select(timeout=remaining)
            if not events:
                raise _ExchangeTimeout()
            for key, _mask in events:
                fd = key.fd
                if fd == in_fd:
                    try:
                        sent += os.write(fd, payload[sent:sent + 65536])
                    except BlockingIOError:
                        continue
                    except OSError:
                        sent = len(payload)
                    if sent >= len(payload):
                        sel.unregister(fd)
                        in_fd = None
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                elif fd == out_fd:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        sel.unregister(fd)
                        out_fd = None
                    else:
                        out += chunk
                        if len(out) > _MAX_RESPONSE:
                            raise _ExchangeTooBig()
                else:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        sel.unregister(fd)
                        err_fd = None
                    elif len(err) < 4096:
                        err += chunk
    finally:
        sel.close()
    return bytes(out), bytes(err)


def _env_runner():
    cmd = (os.environ.get(CMD_ENV) or "").strip()
    if not cmd:
        return None

    def run(pack: dict) -> dict:
        deadline = time.monotonic() + _TIMEOUT_S
        proc = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        try:
            try:
                data, err = _exchange(proc, json.dumps(pack).encode(),
                                      deadline)
            except _ExchangeTimeout:
                raise LLMContractError(
                    f"{CMD_ENV} timed out after {_TIMEOUT_S}s "
                    f"(no complete response)")
            except _ExchangeTooBig:
                raise LLMContractError(
                    f"{CMD_ENV} exceeded {_MAX_RESPONSE} bytes; the contract "
                    f"is a permutation of ids")
            except OSError as exc:
                raise LLMContractError(f"{CMD_ENV} failed: {exc}")
            try:
                rc = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                raise LLMContractError(f"{CMD_ENV} timed out")
            if rc != 0:
                raise LLMContractError(
                    f"{CMD_ENV} exited {rc}: "
                    f"{err.decode('utf-8', 'replace')[:200]}")
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            for f in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    f and f.close()
                except Exception:
                    pass
        return json.loads(data)
    return run


def validate(raw, ids) -> tuple[list, dict]:
    """Enforce the subset-permutation contract; returns (order, notes)."""
    if not isinstance(raw, dict):
        raise LLMContractError(f"response is {type(raw).__name__}, not dict")
    order = raw.get("order")
    if not isinstance(order, list):
        raise LLMContractError("response has no 'order' list")
    idset = set(ids)
    seen = set()
    for i in order:
        if i not in idset:
            raise LLMContractError(
                f"id {i!r} was never produced by the engine — the model may "
                f"not invent candidates")
        if i in seen:
            raise LLMContractError(f"id {i!r} repeated")
        seen.add(i)
    notes = raw.get("notes") or {}
    if not isinstance(notes, dict):
        raise LLMContractError("'notes' is not a dict")
    clean_notes = {}
    for k, v in notes.items():
        try:
            ik = int(k)
        except (TypeError, ValueError):
            raise LLMContractError(f"note key {k!r} is not a suggestion id")
        if ik not in idset:
            raise LLMContractError(f"note for unknown id {ik}")
        if not isinstance(v, str):
            raise LLMContractError(f"note for id {ik} is not a string")
        note = " ".join(v.split())[:_MAX_NOTE]
        if _SASS_SHAPE.search(note):
            raise LLMContractError(
                f"note for id {ik} spells what looks like a SASS instruction; "
                f"model prose must never be copyable as an assembly candidate")
        clean_notes[ik] = note
    return order, clean_notes


def rerank_payload(payload: dict, runner=None) -> dict:
    """Apply the env-gated assist to a suggest() payload in place; breaches and failures never
    change the order, they are recorded in payload['llm']."""
    sugg = payload.get("suggestions") or []
    if not sugg:
        payload["llm"] = {"mode": "skipped", "note": "no suggestions"}
        return payload
    if runner is None:
        runner = _env_runner()
    if runner is None:
        payload["llm"] = {"mode": "stub",
                          "note": f"no {CMD_ENV} configured; deterministic "
                                  f"order kept"}
        return payload
    ids = [s["id"] for s in sugg]
    try:
        raw = runner(context_pack(payload))
        order, notes = validate(raw, ids)
    except LLMContractError as e:
        payload["llm"] = {"mode": "error", "error": str(e)}
        return payload
    except Exception as e:  # Operational: subprocess/JSON.
        payload["llm"] = {"mode": "error",
                          "error": f"{type(e).__name__}: {e}"}
        return payload
    by_id = {s["id"]: s for s in sugg}
    # The model may break ties within a safety tier, never lift a confirmation-required row above
    # one needing none: any inversion is a breach.
    ranked = [by_id[i] for i in order]
    seen_confirm = False
    for s in ranked:
        if s.get("requires_confirmation"):
            seen_confirm = True
        elif seen_confirm:
            payload["llm"] = {
                "mode": "error",
                "error": (f"id {s['id']} was moved below a "
                          f"confirmation-required candidate: the model may "
                          f"only break ties inside one safety tier")}
            return payload
    payload["suggestions"] = ranked
    for i, note in notes.items():
        if i in by_id:
            by_id[i]["llm_note"] = note
    dropped = [i for i in ids if i not in set(order)]
    # auto_apply_id is core-owned; it must not point at a row the model dropped from display.
    if payload.get("auto_apply_id") is not None \
            and payload["auto_apply_id"] not in set(order):
        payload["auto_apply_id"] = None
    payload["llm"] = {"mode": "reranked", "dropped": dropped}
    return payload
