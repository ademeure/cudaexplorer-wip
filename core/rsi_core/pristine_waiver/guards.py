"""Guard-slice, branch-reach (via Tarjan SCC _reach_bits), and branch-preservation rules.

Pure, standard library only.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, NamedTuple, Optional

from . import model, standin
from .cfg import (
    _control_gone,
    _inserted,
    _kept_edges_preserved,
    _kept_in_order,
    _preds,
    _reach_bits,
    _rewritten_writes,
    _same_row,
    _succ_of,
    _transfers_kept,
)
from .exit_paths import _exit_paths
from .liveness import _inserted_writes
from .model import (
    Program,
    _control_rows,
    _landings,
    _once,
    _per_pair,
    _private_store,
    _roots,
    _rows_rw,
    _writes_at,
)
from .tokens import (
    _CONTROL_ROOTS,
    _ENDS_LANES,
    _SPILL,
    CALL_ROOTS,
    _guard_pred,
    _lane_row,
    _loads,
    _slot,
    _stores,
    _uniform,
    guard_text,
)


class _BranchRows(dict):
    """Row readings with a dependency cache local to these predecessors."""


class _BranchInputs(NamedTuple):
    """Register readings on paths to the relevant branches or stores in each graph."""
    edited: _BranchRows
    pristine: _BranchRows


def _slice_deps(prog: Program, rw=None) -> Dict[str, set]:
    deps: Dict[str, set] = {}
    for reads, writes in set(_rows_rw(prog) if rw is None else rw.values()):
        for w in writes:
            deps.setdefault(w, set()).update(reads)
    return deps


def _guard_slice(prog: Program, preds: set, rw=None) -> set:
    """``preds`` and every register they depend on: a row that writes a member adds its reads,
    to the fixpoint. That is reachability over {register: what its writers read}, so each
    register's closure is found once per program or predecessor set."""
    if not preds:
        return set()        # (an empty slice reads no row: a program with no branch input)
    deps, memo = _once(prog if rw is None else rw, "_slice_deps", lambda: (_slice_deps(prog, rw), {}))
    want: set = set()
    for x in preds:
        got = memo.get(x)
        if got is None:
            seen, todo = {x}, [x]
            while todo:
                for r in deps.get(todo.pop(), ()):
                    if r not in seen:
                        seen.add(r)
                        todo.append(r)
            got = memo[x] = frozenset(seen)
        want |= got
    return want


def _control_row_reads(prog: Program, keep=None) -> Dict[int, FrozenSet[str]]:
    roots = _roots(prog)
    got = _once(prog, "_control_row_reads", dict)
    rows = _control_rows(prog)
    if keep is None and len(got) == len(rows):
        return got
    if keep is not None:
        rows = [k for k in rows if keep(k)]
    for k in rows:
        if k not in got:
            if roots[k] in CALL_ROOTS:
                g = _guard_pred(prog.texts[k])
                got[k] = frozenset((g,) if g is not None else ())
            else:
                got[k] = frozenset(model._reads_at(prog, k)) - {"RZ", "URZ", "PT", "UPT"}
    return got if keep is None else {k: got[k] for k in rows}


def _control_reads(prog: Program, keep) -> set:
    """CALL contributes only its guard: external-call data reads would name every register. Each
    control row is read once per program (``_control_row_reads``), whatever ``keep`` asks."""
    return set().union(*_control_row_reads(prog, keep).values())


def _kept_control_reads(prog: Program, branches: Optional[FrozenSet[int]] = None) -> set:
    """What the kept control rows read, only those in ``branches`` when it is given."""
    if branches is None:
        return _once(prog, "_kept_control_reads",
                     lambda: _control_reads(prog, lambda k: prog.pcs[k] is not None))
    return _control_reads(prog, lambda k: prog.pcs[k] is not None and k in branches)


def _branch_rows(prog: Program, pristine: Program) -> List[int]:
    """The rows that decide where lanes go, in the edited program or where the original's sit."""
    return sorted((set(_control_rows(prog)) | {
        prog.row_of(pristine.pcs[k]) for k in _control_rows(pristine)}) - {None})


def _bits(ctl: List[int], rows) -> int:
    at = {r: i for i, r in enumerate(ctl)}
    return sum(1 << at[r] for r in set(rows) if r in at)


def _or_rows(upto: List[int], rows) -> int:
    out = 0
    for k in rows:
        out |= upto[k]
    return out


def _branch_reach(prog: Program, pristine: Program) -> tuple:
    """(the branch rows; for each row, the bit set of branch rows a path from which reaches it,
    itself included; the bit set of branch rows that reach a row whose successors cannot be
    read). One pass over the strongly connected components (``_reach_bits``), so straight code and
    loops alike cost one visit a row (a stack from the bottom re-ran each branch
    through every row below)."""
    ctl, succ = _branch_rows(prog, pristine), _succ_of(prog)
    bits_map, unknown = _reach_bits(succ, ctl)
    n = len(prog.texts)
    upto = [bits_map.get(k, 0) for k in range(n)]
    return ctl, upto, unknown


def _loaded_branches(prog: Program) -> tuple:
    """(the control rows that read, by name and whatever the order, what a load gave; the rows
    that may write memory)."""
    loads = [k for k, t in enumerate(prog.texts) if _loads(t or "")]
    if not loads:
        return frozenset(), frozenset()
    rw = _rows_rw(prog)
    got = set().union(*(rw[k][1] for k in loads))
    readers: Dict[str, List[int]] = {}
    for k, (r, _w) in enumerate(rw):
        for x in r:
            readers.setdefault(x, []).append(k)
    todo = list(got)
    while todo:
        for k in readers.get(todo.pop(), ()):
            new = set(rw[k][1]) - got
            got |= new
            todo.extend(new)
    return (frozenset(k for k, r in _control_row_reads(prog).items() if r & got),
            frozenset(k for k, t in enumerate(prog.texts) if _stores(t or "")))


def _with_store_branches(prog, pristine, ctl, upto, bits):
    def build():
        loaded, stores = _loaded_branches(prog)
        return _bits(ctl, loaded), _or_rows(upto, stores)

    loaded, stores = _per_pair(prog, pristine, "branch_stores", build)
    return bits | stores if bits & loaded else bits


def _reaching(prog: Program, pristine: Program, rows, *, scoreboard: bool = False) -> FrozenSet[int]:
    """The branch rows (``_branch_rows``) from which a path reaches a row of ``rows``. A row whose
    successors cannot be read may go anywhere, so every row that reaches it counts (item 2:
    a branch no path leads from to the pair cannot decide whether the pair runs). When a branch
    among them reads what a load gave, every branch that reaches a store counts too: a branch
    that decides a store decides what another warp, block or launch loads (a
    producer warp's flag that a consumer warp's branch polls). Scoreboard pairs defer the
    store check to ``_scoreboard_inputs`` so it uses the branches' predecessors."""
    # A floor or non-marker acceptance needs the full register scan even with no branches,
    # loads or branch inputs. A scoreboard recheck need only read its window until the
    # branch or guard rule asks for other rows.
    if not scoreboard:
        _rows_rw(prog)
        _control_row_reads(pristine)
    ctl, upto, anywhere = _per_pair(prog, pristine, "branch_reach",
                                    lambda: _branch_reach(prog, pristine))
    bits = anywhere
    for k in rows:
        if scoreboard:
            model._reads_at(prog, k)
        bits |= upto[k]
    if not bits:
        return frozenset()
    if not scoreboard:
        bits = _with_store_branches(prog, pristine, ctl, upto, bits)
    return frozenset(r for i, r in enumerate(ctl) if bits >> i & 1)


def _before(prog: Program, targets) -> _BranchRows:
    """Read every predecessor, including loops and transfers that may go anywhere."""
    rows = set(targets)
    if not rows:
        return _BranchRows()
    rows.update(k for k, ss in enumerate(_succ_of(prog)) if ss is None)
    pred, todo = _preds(prog), list(rows)
    while todo:
        for k in pred[todo.pop()]:
            if k not in rows:
                rows.add(k)
                todo.append(k)
    return _BranchRows((k, (model._reads_at(prog, k), _writes_at(prog, k))) for k in sorted(rows))


def _scoreboard_inputs(prog: Program, pristine: Program, branches: FrozenSet[int]):
    """Include branches deciding possible stores, even in another body. A stand-in
    can hide the original load, so look for it on both sides of the edit."""
    def originals(rows):
        return {p for k in rows if (p := pristine.row_of(prog.pcs[k])) is not None}

    def loaded(program, targets, rows):
        inputs = _guard_slice(program, _control_reads(program, targets.__contains__), rows)
        return any(w & inputs and _loads(program.texts[k]) for k, (_, w) in rows.items())

    ctl, upto, _ = _per_pair(prog, pristine, "branch_reach", lambda: _branch_reach(prog, pristine))
    kept = originals(branches)
    edited, source = _before(prog, branches), _before(pristine, kept)
    if loaded(prog, branches, edited) or loaded(pristine, kept, source):
        bits = _or_rows(upto, (k for k, t in enumerate(prog.texts) if _stores(t)))
        branches |= frozenset(k for i, k in enumerate(ctl) if bits >> i & 1)
        kept = originals(branches)
        if not branches.issubset(edited):
            edited = _before(prog, branches)
        if not kept.issubset(source):
            source = _before(pristine, kept)
    # A divergent sibling can set a warp-wide input without a path back to
    # this branch. Keep the whole-program proof for those dependencies.
    deps = _guard_slice(pristine, _control_reads(pristine, kept.__contains__), source)
    deps |= _guard_slice(prog, _kept_control_reads(prog, branches), edited)
    if any(_uniform(r) for r in deps):
        bits = _with_store_branches(prog, pristine, ctl, upto, _bits(ctl, branches))
        return frozenset(k for i, k in enumerate(ctl) if bits >> i & 1), None
    return branches, _BranchInputs(edited, source)


def _changes(prog, pristine, replaced, scope):
    if scope is not None:
        return _rewritten_writes(prog, pristine, replaced, scope.edited, scope.pristine)
    return _per_pair(prog, pristine, "rewritten_opaque" if replaced else "rewritten",
                     lambda: _rewritten_writes(prog, pristine, replaced))


def _slice_unperturbed(prog: Program, pristine: Program, preds: set,
                       at: Optional[list] = None, seen: Optional[dict] = None,
                       trust: Optional[list] = None, both_senses: bool = False,
                       whose: str = "a guard of the pair", inserted: bool = True,
                       branches: Optional[FrozenSet[int]] = None,
                       scope: Optional[_BranchInputs] = None) -> Optional[str]:
    """None when what ``preds`` and every kept control row read survives the edit, else the
    refusal, which names ``whose`` inputs moved. The guard rule (``_guards_unperturbed``) passes
    the pair's guards, and the branch rule (``_branches_unperturbed``) none, so it asks only that
    every kept branch decides as the original's did. ``at``, ``seen`` and ``trust`` are as for
    ``_guards_unperturbed``. With ``inserted=False``, ``_inserted_reach`` judges inserted writes
    separately. Inserted control can change a lane exchange that feeds either rule.
    ``branches``: the edited rows whose control counts (those that can reach the
    pair, ``_reaching``), None for every kept one."""
    ins, banks, ctl = _once(prog, "_inserted", lambda: _inserted(prog))
    roots = _roots(prog)
    br_e = _kept_control_reads(prog, branches)
    if banks and (preds or br_e):
        if at is not None:
            at.extend(banks)
        return ("an inserted %s rewrites the predicate bank %s reads"
                % (roots[banks[0]], whose))
    # Lane exchanges read other active lanes; inserted control can change
    # their guard result without writing a register. Kept control inputs
    # also join the slice: branches/exits/jump indices select guard definitions.
    sl_e = _guard_slice(prog, set(preds) | br_e, scope.edited if scope else None)
    if seen is not None:
        # whatever inserted_write_dead says: that proof excuses the writes, not the slice
        seen["guard_slice"] = frozenset(sl_e)
    # (the writes of the kept lane exchanges, one set: any of them in the slice refuses)
    def lane_writes():
        rows = scope.edited.items() if scope else enumerate(_rows_rw(prog))
        return frozenset().union(*(w for k, (_r, w) in rows
                                   if prog.pcs[k] is not None and _lane_row(prog.texts[k])))

    if ctl and sl_e and _once(scope.edited if scope else prog, "_lane_writes", lane_writes) & sl_e:
        # an exit path ends only lanes the original ends at once (_exit_paths)
        quiet = _per_pair(prog, pristine, "exit_paths", lambda: _exit_paths(prog, pristine))
        moved = [k for k in ctl if k not in quiet]
        if moved:
            if at is not None:
                at.extend(moved)
            return ("%s comes from a lane exchange (a vote or a shuffle), and an inserted "
                    "control row may change which lanes it reads" % whose)
    if both_senses:
        return None
    # an opaque run's writes, and the region it stands in for, change no value the compiler knew
    ex_e, ex_p = standin._opaque_excused(prog, pristine)
    if inserted and not prog.inserted_write_dead and sl_e:
        sl = sl_e
        first = None
        trusted = []
        for k, w, t in _per_pair(prog, pristine, "inserted_writes",
                                 lambda: _inserted_writes(prog, pristine, ins)):
            if k in ex_e:
                continue
            hit = sorted(w & sl)
            if hit:
                first = first or ("an inserted row writes %s, which %s%s depends on"
                                  % (hit[0], whose, " (%s)" % ", ".join(sorted(preds))
                                     if preds else ""))
                if at is None:
                    break
                at.append(k)
            elif t & sl:
                trusted.append(k)
        if first is not None:
            return first
        if trust is not None:
            trust.extend(trusted)
    # Retain original slice definitions verbatim, including kept branch
    # predicates that select reaching definitions. Removed branches no longer
    # select anything.
    br = _per_pair(prog, pristine, "br", lambda: _control_reads(
        pristine, lambda k: prog.row_of(pristine.pcs[k]) is not None)) if branches is None else \
        _control_reads(pristine, lambda k: prog.row_of(pristine.pcs[k]) in branches)
    sl_p = _guard_slice(pristine, set(preds) | br, scope.pristine if scope else None)
    # Even an unconditional BRA with no inputs can hide the pair until the edit replaces it.
    if (sl_e or sl_p or (not inserted and _control_gone(prog, pristine))) \
            and not _kept_edges_preserved(prog, pristine):
        return ("the edit adds a path between rows of the original (a deleted or rewritten "
                "exit or branch, or a new fall-through); %s may be reached another way" % whose)
    if sl_p and _changes(prog, pristine, ex_p, scope) & sl_p:
        return ("a row of the original that sets what %s depends on is gone or rewritten"
                % whose)
    # (a reorder matters only to a row that reads: with no guard and no branch input there is none)
    if (sl_e or sl_p) and not _once(prog, "_kept_in_order", lambda: _kept_in_order(prog)):
        return ("the edit reorders the original's rows; %s may read another definition"
                % whose)
    land_e, land_p = _landings(prog), _landings(pristine)
    if land_e is None or land_p is None:
        return "a branch whose target cannot be read"
    if not inserted:
        return None     # (``_transfers_kept`` judges inserted transfers too: ktime's dual copy has them)
    return _per_pair(prog, pristine, "transfers",
                     lambda: _transfers_kept(prog, pristine, land_e, land_p))


def _guards_unperturbed(prog: Program, pristine: Program, j: int, i: int,
                        kind: str = "", at: Optional[list] = None,
                        seen: Optional[dict] = None,
                        trust: Optional[list] = None) -> Optional[str]:
    """None when the pair's guard inputs survive the edit, else the refusal. Liveness follows the
    edited CFG; retained edges and definitions follow the pristine one. ``at`` collects the
    inserted rows the refusal rests on, so ktime can drop their stamps. ``seen["guard_slice"]``
    receives the slice the rule computed (``guard_slice``), empty while the rule does not apply.
    ``trust`` collects the inserted rows that pass only by the scheduler's liveness."""
    if seen is not None:
        seen["guard_slice"] = frozenset()
    roots = _roots(prog)
    # Guard relations matter along the dependency chain: producer writes
    # (reads for WAR), middle rows touching that chain or writing consumer
    # inputs/outputs, then consumer. Classes without register dependencies
    # take every data row. Branch guards select control, checked elsewhere.
    pw_, pr_ = _writes_at(prog, j), model._reads_at(prog, j)
    cw_, cr_ = _writes_at(prog, i), model._reads_at(prog, i)
    if kind in ("raw", "waw", "war", "contract"):
        # WAR follows producer reads, not its writes.
        chain = set(pr_) if kind == "war" else set(pw_)
        near = set(cr_) | set(cw_)
        data = [j]
        for k in range(j + 1, i):
            w, r = _writes_at(prog, k), model._reads_at(prog, k)
            if roots[k] in _CONTROL_ROOTS and not w:
                continue        # a branch, a barrier: no register written
            if r & chain or w & chain or w & near:
                data.append(k)
                chain |= w
        data.append(i)
    else:
        # the pair's own rows count whatever their kind: a BAR floor's BAR, a branch that is its
        # flow break or an S7 waiter writes nothing, yet its guard decides whether the pair
        # applies
        data = [k for k in range(j, i + 1)
                if roots[k] not in _CONTROL_ROOTS or k in (j, i)]
    guarded = [k for k in data if guard_text(prog.texts[k])]
    guards = {guard_text(prog.texts[k]) for k in guarded}
    if len(guarded) < 2:
        # One guarded chain row implies no relation between two guards.
        return None
    gps = {_guard_pred(prog.texts[k]) for k in guarded}
    both_senses = False
    if len(gps) == 1:
        g = next(iter(gps))
        if not any(g in _writes_at(prog, k) for k in range(guarded[0], guarded[-1])):
            if len(guards) == 1:
                # One unchanged guard makes all guarded rows run together.
                return None
            # Opposite senses of one unchanged predicate run exclusively per lane.
            # First check bank moves and lane exchanges: changed active lanes can
            # change votes without register writes. Exclusivity covers only thread
            # registers/predicates (R/P); divergent lanes can both write warp-wide UR/UP.
            conflict = (pw_ & (cr_ | cw_)) | (pr_ & cw_)
            written = set().union(*(_writes_at(prog, k) for k in guarded))
            both_senses = bool(conflict) and not any(
                _uniform(r) for r in conflict | written)
    preds = {_guard_pred(prog.texts[k]) for k in data} - {None}
    return _slice_unperturbed(prog, pristine, preds, at=at, seen=seen, trust=trust,
                              both_senses=both_senses)


def _spill_restores(prog: Program, ins, rw) -> Dict[int, int]:
    """Map a spill reload to its save only on a straight path with the same slot and base.
    The instrumenter can borrow the register, but a kept write makes the saved value stale."""
    spills = {k: (m[1], (m[2], "".join((m[3] or m[6]).split()), m[4] or m[5]))
              for k in ins if (m := _SPILL.match((prog.texts[k] or "").strip()))
              and m[2] in ("", ".32", ".64", ".128")}
    restores = {}
    for k, (op, key) in spills.items():
        if op != "LDL":
            continue
        pred, v = _preds(prog), k
        while v and pred[v] == [v - 1]:
            v -= 1
            if spills.get(v) == ("STL", key):
                restores[k] = v
                break
            if (_stores(prog.texts[v]) or _roots(prog)[v] in _CONTROL_ROOTS or "R1" in rw[v][1]
                    or prog.pcs[v] is not None and rw[v][1] & rw[k][1]):
                break
    return restores


def _inserted_reach(prog: Program, pristine: Program,
                    branches: Optional[FrozenSet[int]] = None,
                    scope: Optional[_BranchInputs] = None, *,
                    store_inputs: Optional[set] = None) -> Optional[str]:
    """Check inserted writes to the inputs of kept branches or, with ``store_inputs``, the
    stores that can supply their loads. A write matters if a path from it reaches a kept read
    before a sure overwrite (item 3: an inserted ``MOV R4, 0x0`` before the ISETP
    deciding a branch turns it while the original's MOV R4 stays). Reads by inserted rows do not
    count, so ktime's dual copy, whose inserted ISETP feeds only its own inserted branch, is kept,
    and neither does a spill restore (an inserted ``LDL Rv`` from the slot an inserted ``STL``
    of Rv filled without a kept write in between, ``_spill_restores``), nor a row no lane reaches
    (one after a trap that never returns). An unknown successor counts as a read."""
    ins = _once(prog, "_inserted", lambda: _inserted(prog))[0]
    if not ins or prog.inserted_write_dead:
        return None
    if scope:
        ins = [k for k in ins if k in scope.edited]
        if not ins:
            return None
    reads = _kept_control_reads(prog, branches) if store_inputs is None else store_inputs
    sl = _guard_slice(prog, reads, scope.edited if scope else None)
    if not sl:
        return None
    rw = scope.edited if scope else _rows_rw(prog)
    succ, ex_e = _succ_of(prog), standin._opaque_excused(prog, pristine)[0]
    run, todo = {0}, [0]
    while todo and run is not None:
        ss = succ[todo.pop()]
        if ss is None:
            run = None          # (a row that may go anywhere: every row may run)
            break
        todo.extend(y for y in ss if y not in run)
        run.update(ss)
    restores = _spill_restores(prog, ins, rw) if run is not None else {}
    saves = set(restores.values())
    whose = ("a branch of the program" if store_inputs is None else
             "a store that may supply a branch's load")
    for r in sorted(frozenset().union(*(rw[k][1] for k in ins)) & sl):
        todo = [k for k in ins if r in rw[k][1] and k not in ex_e and k not in restores
                and (run is None or k in run)]
        if store_inputs is not None and todo and _uniform(r):
            # Another group of lanes can read the write without a path from it.
            return "an inserted row writes %s, which %s depends on" % (r, whose)
        seen = set(todo)
        while todo:
            k = todo.pop()
            for y in (succ[k] if succ[k] is not None else [None]):
                if scope and y is not None and y not in rw:
                    continue
                # A save can carry an earlier inserted write past the reload.
                if y is None or (prog.pcs[y] is not None or y in saves) and r in rw[y][0]:
                    return ("an inserted row writes %s, which %s depends on, "
                            "and a kept row may read it" % (r, whose))
                if y not in seen and not (r in rw[y][1] and r in model._kills_at(prog, y)):
                    seen.add(y)
                    todo.append(y)
    return None


def _branch_memory(prog: Program, pristine: Program,
                   branches: Optional[FrozenSet[int]] = None,
                   scope: Optional[_BranchInputs] = None) -> Optional[str]:
    """The unperturbed-branches rule's memory clause. A store that may supply a kept branch's load can turn it
    if the edit changes the store, its guard, its address or the value it writes."""
    br = _control_reads(pristine, lambda k: prog.row_of(pristine.pcs[k]) is not None and (
        branches is None or prog.row_of(pristine.pcs[k]) in branches))
    if not br:
        return None
    rw = scope.pristine if scope else _rows_rw(pristine)
    inputs = _guard_slice(pristine, br, scope.pristine if scope else None)
    loads = [k for k, t in enumerate(pristine.texts) if _loads(t)]
    if not any(rw[k][1] & inputs for k in loads if not scope or k in rw):
        return None
    return _per_pair(prog, pristine, "branch_memory_stores",
                     lambda: _branch_stores(prog, pristine, loads))


def _store_lanes_changed(prog: Program, pristine: Program, deps: set,
                         scope: Optional[_BranchInputs]) -> bool:
    """Can an inserted or rewritten exit remove lanes from a kept exchange feeding a store?"""
    exits = []
    for k, root in enumerate(_roots(prog)):
        if root in _ENDS_LANES:
            p = pristine.row_of(prog.pcs[k])
            if p is None or not _same_row(prog, k, pristine, p):
                exits.append(k)
    if not exits:
        return False
    rows = scope.edited.items() if scope else enumerate(_rows_rw(prog))
    exchanges = {k for k, (_, w) in rows if w & deps and prog.pcs[k] is not None
                 and _lane_row(prog.texts[k])}
    before = _before(prog, exchanges)
    # An unconditional exit cuts the very fall-through we need to check.
    return any(k in before or k + 1 in before for k in exits)


def _branch_stores(prog: Program, pristine: Program, loads: List[int]) -> Optional[str]:
    """Once a load feeds a branch, the same possible stores count for every pair."""
    proots = _roots(pristine)
    # An STS cannot supply an LDG. Keep this exception to global loads and shared
    # stores so no other store can carry the value to global memory.
    sts_disjoint = all(proots[k] == "LDG" for k in loads)
    # an inline SASS stand-in's region and the run that replaces it change no value the compiler
    # knew (``_opaque_excused``), as for the guard rule
    ex_e, ex_p = standin._opaque_excused(prog, pristine)
    stores = {}
    slots = {_slot(pristine.texts[k]) for k, root in enumerate(proots) if root.startswith("LDL")}
    for k, t in enumerate(pristine.texts):
        if _stores(t) and k not in ex_p:
            if proots[k] != "STS":
                sts_disjoint = False
            e = prog.row_of(pristine.pcs[k])
            if e is None or not _same_row(prog, e, pristine, k):
                return ("a row of the original that may write memory a branch's input is loaded "
                        "from is gone or rewritten")
            # A local store is the thread's own. Only a reload from its slot can pass it on.
            if not proots[k].startswith("STL") or _slot(t) in slots:
                stores[k] = e
    for k, t in enumerate(prog.texts):
        if not _stores(t) or k in ex_e or _private_store(prog, k):
            continue
        if sts_disjoint and _roots(prog)[k] == "STS":
            continue
        # A kept PC can acquire a store even if the original had none there.
        p = pristine.row_of(prog.pcs[k])
        if p is not None and _same_row(prog, k, pristine, p):
            continue
        change = "an inserted" if prog.pcs[k] is None else "a rewritten"
        return f"{change} row may write memory a branch's input is loaded from (row {k})"
    # A producer warp's store guard can be set anywhere in the program, even
    # when a stand-in left no load in the edited branch's predecessors.
    guards = {_guard_pred(pristine.texts[k]) for k in stores} - {None}
    if guards and _changes(prog, pristine, ex_p, None) & _guard_slice(pristine, guards):
        return ("a row of the original that sets the guard of a store, which may write memory a "
                "branch's input is loaded from, is gone or rewritten")
    if not stores or sts_disjoint:
        return None

    # A later store can feed the load in another block or launch. Follow the
    # store's own predecessors in both graphs, including all address and data
    # registers the schema names. A uniform input can come from a sibling path.
    source, edited = _before(pristine, stores), _before(prog, stores.values())
    reads = set().union(*(source[k][0] for k in stores))
    deps = _guard_slice(pristine, reads, source) | _guard_slice(prog, reads, edited)
    scope = _BranchInputs(edited, source)
    if any(_uniform(r) for r in deps):
        scope = None
        deps = _guard_slice(pristine, reads) | _guard_slice(prog, reads)
    if _changes(prog, pristine, ex_p, scope) & deps:
        return ("a row of the original that sets the address or data of a store, which may write "
                "memory a branch's input is loaded from, is gone or rewritten")
    if _store_lanes_changed(prog, pristine, deps, scope):
        return ("an inserted or rewritten exit may change the result of a lane exchange "
                "that feeds a store supplying a branch's load")
    return _inserted_reach(prog, pristine, scope=scope, store_inputs=reads)


def _branches_unperturbed(prog: Program, pristine: Program,
                          branches: Optional[FrozenSet[int]] = None, *,
                          scoreboard: bool = False) -> Optional[str]:
    """None or the refusal of the unperturbed-branches rule. A pair runs only where the branches
    send lanes, and the original's spacing proves nothing about a pair its branches never let run:
    an always-taken ``@P0 BRA`` over the pair hides it, and an edit that replaces the ISETP setting
    P0 runs it for the first time at the original's spacing. So the waiver keeps a pair only
    while no row of the original that a kept branch's input is computed from is rewritten,
    removed or reordered, no exit or branch is deleted (``_slice_unperturbed`` with no guard of the
    pair's own), and, when such an input is loaded from memory, the edit preserves the
    stores that may supply that load and their inputs (``_branch_memory``).
    An inserted row's write counts where it reaches a kept read (``_inserted_reach``).
    ``branches``: the branch rows that can reach the pair (``_reaching``), so only a branch that
    can decide whether the pair runs counts; None for every branch. The fact is found once per
    (edited, original) pair and set of branches."""
    def compute(branches, scope=None):
        why = _slice_unperturbed(prog, pristine, set(), whose="a branch of the program",
                                 inserted=False, branches=branches, scope=scope)
        return (why or _inserted_reach(prog, pristine, branches, scope)
                or _branch_memory(prog, pristine, branches, scope))

    if scoreboard and branches:
        # Two branches can read the same predicate with different predecessors.
        memo = _per_pair(prog, pristine, "scoreboard_branches", dict)
        if branches not in memo:
            memo[branches] = compute(*_scoreboard_inputs(prog, pristine, branches))
        return memo[branches]
    memo = _per_pair(prog, pristine, "branches_unperturbed", dict)
    key = branches if branches is None else (
        # the rule reads ``branches`` only through what those branches read, here and in the
        # original, so pairs whose branches read alike share one answer (once per
        # set of branches, a straight-line kernel's rule cost O(pairs x rows))
        frozenset(_kept_control_reads(prog, branches)),
        frozenset(_control_reads(pristine, lambda k: prog.row_of(pristine.pcs[k]) in branches)))
    if key not in memo:
        memo[key] = compute(branches)
    return memo[key]
