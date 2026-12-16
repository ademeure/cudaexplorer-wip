"""The exit block and its sites as an Emitter mixin: one store block per shard, the EXIT
sites that fall or branch into it, and D5's zero ladder."""
from __future__ import annotations

import re

from . import epilogue as _epi
from .emit_law import VECTOR_GAP, _root
from .epilogue import (EXIT_BLOCK_LABEL, EXIT_COPY_SETTLE_CTRL, SLOT_DONE_LABEL,
                       SLOT_SLOW_LABEL, pinned_ctrl)
from .model import KtimeError, record_shard_note, row_ref

_UP_SAVE_ROW = re.compile(r"UP2UR\.B3 UR(\d+), UPR, UR(\d+), 0xff")
_UP_VOTE_ROW = re.compile(r"VOTEU\.ALL UP([0-6]), !?P[0-6]")
_UP_BRANCH_ROW = re.compile(r"BRA\.U UP([0-6]), `\(")
# The exit-word spacer between the vote and the branch: its UR must not be the save's.
_SPACER_ROW = re.compile(r"UMOV UR(\d+), ")
# The marks epilogue.exit_site_rows puts on THE UP SAVE's own rows.
_UP_SAVE_KEYS = ("up_settle", "up_save", "up_restore")


def _check_up_save_site(rows: list) -> None:
    """THE UP SAVE: a site that saves the uniform predicates is exactly the pinned settle
    NOP, the save, the vote into a UP, the pinned spacer, the branch on that UP and the pinned
    restore from the save's UR (epilogue.exit_site_rows), so the restore is the last row in front
    of the EXIT, on the path where the warp stays. The spacer writes another UR than the save's,
    so the restore reads back what the save wrote. Only a test's negative build ships no restore
    (epilogue.EXIT_UP_RESTORE False). A row of the pair in any other shape refuses."""
    if not any(r.get(k) for r in rows for k in _UP_SAVE_KEYS):
        return
    texts = [r["sass"] for r in rows]
    want = 6 if _epi.EXIT_UP_RESTORE else 5
    ok = len(rows) == want
    if ok:
        save = _UP_SAVE_ROW.fullmatch(texts[1])
        vote = _UP_VOTE_ROW.fullmatch(texts[2])
        branch = _UP_BRANCH_ROW.match(texts[4])
        spacer = _SPACER_ROW.match(texts[3])
        ok = (rows[0].get("up_settle") and texts[0] == "NOP"
              and rows[0]["control"] == _epi.EXIT_UP_SETTLE_CTRL
              and save is not None and save.group(1) == save.group(2)
              and rows[1].get("up_save") and rows[1]["control"] is None
              and vote is not None and rows[2]["control"] is None
              and rows[3].get("spacer") and rows[3]["control"] == _epi.EXIT_VOTE_SPACER_CTRL
              and spacer is not None and spacer.group(1) != save.group(1)
              and branch is not None and branch.group(1) == vote.group(1)
              and not any(r.get(k) for r in rows[2:5] for k in _UP_SAVE_KEYS))
    if ok and want == 6:
        ok = (rows[5].get("up_restore") and texts[5] == _epi.up_restore_text(int(save.group(1)))
              and rows[5]["control"] == _epi.EXIT_UP_RESTORE_CTRL)
    if not ok:
        raise KtimeError("ktime_sched_verify",
                         f"an exit site that saves the uniform predicates is not the pinned NOP, "
                         f"the save, the vote, the pinned spacer into another UR, the branch and "
                         f"the pinned restore from the save's UR: {texts} (emitter bug)")


# The marks epilogue._counting_site_rows puts on THE P SAVE's own rows.
_P_SAVE_KEYS = ("p_save", "p_restore")


def _check_p_save_site(rows: list, guards=()) -> None:
    """THE P SAVE: a counting site that saves a vector P ends in exactly the save of Pk
    into Rs, the ballot, the count, the completion test into Pk, the exit word, the branch on Pk
    and the restore of Pk from Rs (epilogue.p_save_site), behind at most the S7 lead NOP, the
    settle NOP and the join's PLOP3s. Pk is no predicate the ballot or those leading rows name and no guard in
    ``guards`` (every predicate the site's ballot reads), so the save reads the
    kernel's Pk and nothing of the site reads the test's. Every row from the save on is SCHED
    with the branch's attrs, so Emitter._insert_grouped inserts the branch and the restore in
    one op, as the editor's anchor of an inserted branch target needs (sassedit/edits.py,
    _annotate_inserted_branch_targets). Only a test's negative build ships no restore
    (epilogue.EXIT_P_RESTORE False). A row of the pair in any other shape refuses."""
    if not any(r.get(k) for r in rows for k in _P_SAVE_KEYS):
        return
    texts = [r["sass"] for r in rows]
    saves = [i for i, r in enumerate(rows) if r.get("p_save")]
    restore = _epi.EXIT_P_RESTORE
    site = (_epi.p_save_site(texts.__getitem__, len(texts), saves[0], restore)
            if len(saves) == 1 else None)
    ok = site is not None and site.last == len(rows) - 1
    if ok:
        named = {int(p) for t in texts[:site.first] + list(guards)
                 for p in _epi.P_NAMED.findall(t)}
        attrs = rows[site.branch].get("attrs")
        restores = [j for j, r in enumerate(rows) if r.get("p_restore")]
        ok = (site.k not in named and texts[site.branch].startswith(f"@P{site.k} BRA `(")
              and all(rows[j]["control"] is None and rows[j].get("attrs") == attrs
                      for j in range(site.first, len(rows)))
              and restores == ([site.last] if restore else []))
    if not ok:
        raise KtimeError("ktime_sched_verify",
                         f"a counting site that saves a predicate is not the save, the ballot, "
                         f"the count, the completion test into the saved P, the exit word, the "
                         f"branch on that P and the restore from the save's R, all SCHED with "
                         f"the branch's attrs, with the saved P read by nothing in front of it: "
                         f"{texts} (emitter bug)")


class _ExitBlock:
    def _branch_disp(self, text: str, disp_rows: int) -> str:
        """A branch text with its label replaced by a displacement of ``disp_rows`` rows."""
        d = disp_rows * 16
        num = f"-0x{-d:x}" if d < 0 else f"0x{d:x}"
        return text[:text.index("`(")] + num

    def _resolve_group_labels(self, rows: list[dict], labels: dict, error: str) -> tuple:
        """``(placed, ledger texts)`` for a group whose branches name labels of its own rows:
        each label becomes a row distance, which holds because the group goes in as one
        contiguous slot. Any other branch, and any EXIT, refuses with ``error``."""
        placed = [r["sass"] for r in rows]
        texts = [r.get("ledger", r["sass"]) for r in rows]
        by_label = {v: k for k, v in labels.items()}
        for i, t in enumerate(texts):
            if "`(" not in t and _root(t) not in ("BRA", "EXIT"):
                continue
            m = re.search(r"`\(([^)]+)\)", t)
            if _root(t) != "BRA" or m is None or m.group(1) not in by_label:
                raise KtimeError("ktime_sched_verify", error)
            placed[i] = self._branch_disp(placed[i], by_label[m.group(1)] - i)
        return placed, texts

    def emit_labelled_group(self, row: int, rows: list[dict]) -> list:
        """D21: a group with branches inside it (a drain tail: its copy block and the landing
        row every way past the block ends on), placed in front of base row ``row``. A branch
        names a label of the group's own rows. A branch whose target lies in another run puts
        the group in as one op (``_insert_grouped(whole=True)``). -> the placed rows."""
        labels = {i: r["label"] for i, r in enumerate(rows) if r.get("label")}
        placed, texts = self._resolve_group_labels(
            rows, labels, f"a labelled group at {row_ref(row)} branches out of itself or "
                          f"holds an EXIT (emitter bug)")
        return self._insert_grouped(row, rows, ledger=texts, placed=placed, labels=labels,
                                    whole=True)

    def _rows_at(self, row: int, position: str) -> int:
        """Inserted rows recorded at base row ``row`` in ``position``."""
        return sum(len(t) for pos, t in
                   self.inserted_by_origin.get(self.pcs[row], ())
                   if pos == position)

    def _block_first(self) -> int:
        """The exit block's first row in the layout so far: its slot's start plus the rows
        already in that slot when the block went in."""
        at, lead = self._exit_block
        return self.layout_index(at) - self._rows_at(at, "before") + lead

    def emit_exit_fallthrough(self, exit_row: int, rows: list[dict],
                              exit_pp=None, partial: bool = False) -> None:
        """The fall-through EXIT's site: the exit-word UMOV alone, pinned at one cycle in the
        stall of the row before the EXIT. It goes in before the block, so the block lands
        behind it and the rows fall through into it. ``partial``: see emit_exit_site."""
        if getattr(self, "_exit_block", None) is not None:
            raise KtimeError("ktime_sched_verify",
                             "the fall-through site must go in before the "
                             "exit block (emitter bug)")
        texts = [r["sass"] for r in rows]
        if len(texts) != 1 or _root(texts[0]) != "UMOV" or "`(" in texts[0]:
            raise KtimeError("ktime_sched_verify",
                             f"the fall-through site is the exit-word UMOV "
                             f"alone, not {texts} (emitter bug)")
        self._note_partial(exit_row, exit_pp, partial)
        if exit_pp is not None:
            exit_pp.perturbation = "free"
        self._place(exit_row, [(texts[0], 1, None)], pp=exit_pp)

    def emit_exit_block(self, at: int, rows: list[dict], *,
                        terminal_exit: bool = False, drained: bool = False) -> None:
        """Place the shard's one store block right in front of base row ``at``, the last
        unguarded EXIT (its site went in first, so it sits in front). ``terminal_exit``: ``at``
        is the row after a non-fallthrough anchor and the block ends in an EXIT of its own,
        registered with the edit owner (attrs EXIT). Before-inserts keep the block's runs in
        order; its first row carries the label. Every branch site is emitted after the block
        (above ``at`` highest first, below lowest first), so nothing is ever inserted between
        a placed branch and the block. ``drained``: the block holds D21's drain, whose forward
        branches put it in as one op when they cross its runs (``_insert_grouped(whole=)``);
        every other block keeps its runs, so its bytes stay as they were."""
        if at >= len(self.texts):
            raise KtimeError(
                "ktime_exit_block",
                f"{row_ref(at)} is past the function's last row: no row to "
                "sit the exit block in front of")
        if getattr(self, "_exit_block", None) is not None:
            raise KtimeError(
                "ktime_sched_verify",
                "the exit block was emitted twice (emitter bug)")
        # The op carries the assembler's text, the ledger what nvdisasm prints.
        # D14.5: the ring copy's branches stay inside the block's one before-slot, so a
        # displacement is a row distance.
        labels = {0: EXIT_BLOCK_LABEL}
        for i, r in enumerate(rows):
            if r.get("label"):
                labels[i] = r["label"]
        placed, texts = self._resolve_group_labels(
            rows, labels, "the exit block carries no EXIT of its own and no branch out of it "
                          "(emitter bug)")
        lead = self._rows_at(at, "before")
        self._exit_block = (at, lead)
        has_slot_branch = any(r.get("label") in (SLOT_SLOW_LABEL, SLOT_DONE_LABEL)
                              for r in rows)
        self._insert_grouped(at, rows, ledger=texts, placed=placed,
                             labels=labels, whole=drained or has_slot_branch)
        if terminal_exit:
            # The edit owner registers each new EXIT in EIATTR_EXIT_INSTR_OFFSETS.
            self._insert(at, ["EXIT"], None, attrs=["EXIT"])

    def emit_zero_ladder(self, host: int, rows: list[dict]) -> None:
        """D5 zero ladder: its rows right behind the block's EXIT (an after-insert: nothing
        falls into it, and a branch to the next row still lands there). Each chain ends in a
        BRA to the block's label. Goes in after the block and before every site, so the layout
        between a site's branch and its target is final."""
        if getattr(self, "_exit_block", None) is None:
            raise KtimeError("ktime_sched_verify",
                             "the zero ladder goes in after the exit block "
                             "(emitter bug)")
        if getattr(self, "_ladder", None) is not None:
            raise KtimeError("ktime_sched_verify",
                             "the zero ladder was emitted twice (emitter bug)")
        if self._rows_at(host, "after"):
            raise KtimeError("ktime_sched_verify",
                             "a row already sits behind the block's EXIT "
                             "(emitter bug)")
        placed = [r["sass"] for r in rows]
        labels = {i: r["label"] for i, r in enumerate(rows) if r.get("label")}
        first = self.layout_index(host) + 1
        block = self._block_first()
        for i, t in enumerate(placed):
            if "`(" in t:
                if f"`({EXIT_BLOCK_LABEL})" not in t:
                    raise KtimeError("ktime_sched_verify",
                                     f"a ladder row branches to {t!r}, not "
                                     "the block (emitter bug)")
                placed[i] = self._branch_disp(t, block - (first + i))
        self._ladder = (host, {v: k for k, v in labels.items()})
        self._insert_grouped(host, rows, position="after",
                             ledger=[r["sass"] for r in rows], placed=placed,
                             labels=labels)

    def _target_index(self, label: str) -> tuple:
        """``(layout index, anchor row)`` of the inserted row a site's branch names: the block's
        first row or a ladder entry."""
        if label == EXIT_BLOCK_LABEL:
            return self._block_first(), self._exit_block[0]
        ladder = getattr(self, "_ladder", None)
        if ladder is None or label not in ladder[1]:
            raise KtimeError("ktime_sched_verify",
                             f"a site names {label!r}, which no inserted row "
                             "carries (emitter bug)")
        host, offs = ladder
        return self.layout_index(host) + 1 + offs[label], host + 1

    def _note_partial(self, exit_row: int, exit_pp, partial: bool) -> None:
        if not partial:
            return
        self.notes.append(
            f"exit {self.pcs[exit_row]} is a branch target: taken "
            f"entries skip the epilogue (partial coverage)")
        if exit_pp is not None:
            record_shard_note(exit_pp, "partial coverage: EXIT is a "
                                       "branch target, so taken entries "
                                       "skip the stamp and the stores")

    def emit_exit_site(self, exit_row: int, at: int,
                       rows: list[dict], exit_pp=None,
                       partial: bool = False, before: int | None = None,
                       guards: tuple = (), waits_from: tuple = ()) -> int:
        """The rows in front of one EXIT that branches to the block (epilogue.exit_site_rows).
        An unguarded EXIT's exit-word UMOV comes first, pinned at UNIFORM_GAP in the donor's
        stall; a guarded or counted EXIT's vote and branch stay SCHED (the vote reads the
        guard) with the vote spacer between them pinned (the BRA.U reads its UP >= 12 cycles
        after the writer). A counted site's VOTEU.ANY is pinned too and takes the live wait
        masks of ``waits_from``. The branch displacement comes from the layout so far, final for
        the rows between this branch and the block.

        ``partial``: the EXIT is a branch target, so a taken entry lands after these rows and
        never stores (exit_id 0). The rows cannot move behind the EXIT: every original EXIT
        origin stays in place. ``before``: the row this site goes in front of when that is not
        the EXIT: the source row of an edge that would skip the EXIT's site, which takes a copy
        (the reported case, C8), or the BSYNC the EXIT sits right behind, which may take its own
        site. ``guards``: the predicates the site's ballot reads (cfgfacts._site_copies).
        A site away from the EXIT that reads any starts with the settle NOP, since no row read
        them there before. ``waits_from``: the kernel rows whose wait masks the site takes
        (cfgfacts.site_wait_rows; the EXIT and ``before`` always), the rows that wait on those
        guards' scoreboarded writers. The pinned vote takes them, and so does the settle NOP,
        so the join PLOP3s behind it read the guards only after those writers land (C8). When
        the kernel row right behind sets one of those scoreboards, a pinned NOP goes first, so
        the wait never comes one cycle after its set (S7). Returns the number of rows the site
        adds, those NOPs included."""
        site = exit_row if before is None else before
        if site != exit_row and guards:
            settle = {"sass": "NOP", "control": dict(EXIT_COPY_SETTLE_CTRL), "settle": True}
            rows = [settle] + rows
        if any((r.get("spacer") or r.get("vote") or r.get("settle") or r.get("up_settle")
                or r.get("up_restore")) and r["control"] is None for r in rows):
            raise KtimeError("ktime_sched_verify",
                             "an exit site's pinned vote, spacer, settle NOP or restore lost its "
                             "control word (emitter bug)")
        wait = 0
        for row in set(waits_from) | {exit_row, site}:
            wait |= int((self._replaced.get(self.pcs[row]) or self._ctrl_of(row))["wait_mask"])
        rows = [dict(r, control=dict(r["control"], wait_mask=int(
                    r["control"]["wait_mask"]) | wait))
                if r.get("vote") or r.get("settle") else r for r in rows]
        if ((rows[0].get("vote") or rows[0].get("settle"))
                and self._setter_behind(site, "before", wait) is not None):
            # S7: the kernel row right behind sets a scoreboard the first row waits on, and at
            # stall 1 the wait comes one cycle after the set, too soon. The NOP goes in
            # whatever that stall is now, so no later change to it matters. It lands at an own
            # site as well as at a copy, and costs one cycle where it lands.
            rows = [{"sass": "NOP", "control": pinned_ctrl(1), "s7_lead": True}] + rows
        added = len(rows)
        if getattr(self, "_exit_block", None) is None:
            raise KtimeError("ktime_sched_verify",
                             "exit site before the exit block (emitter bug)")
        if site == at:
            raise KtimeError("ktime_sched_verify",
                             "the EXIT the block sits in front of takes "
                             "emit_exit_fallthrough, not a branch site "
                             "(emitter bug)")
        self._note_partial(exit_row, exit_pp, partial)
        _check_up_save_site(rows)
        _check_p_save_site(rows, guards=guards)
        texts = [r["sass"] for r in rows]
        # The branch is the one row naming a label: the last row, except at a site that saves the
        # uniform predicates, whose restore follows it on the path where the warp stays.
        labelled = [i for i, t in enumerate(texts) if "`(" in t]
        if len(labelled) != 1:
            raise KtimeError("ktime_sched_verify",
                             f"an exit site has {len(labelled)} rows naming a label, not its one "
                             f"branch: {texts} (emitter bug)")
        b = labelled[0]
        m = re.search(r"`\(([^)]+)\)", texts[b])
        # Once these rows go in the branch sits right before the EXIT, or right before the
        # restore; the target moves with them when it sits in front.
        target_idx, anchor = self._target_index(m.group(1))
        branch_idx = self.layout_index(site) + b
        target_idx += len(rows) if site < anchor else 0
        placed = list(texts)
        placed[b] = self._branch_disp(texts[b], target_idx - branch_idx)
        if exit_pp is not None:
            exit_pp.perturbation = "free"
        if _root(rows[0]["sass"]) == "UMOV" and rows[0]["control"] is None:
            # An unguarded site's leading word (never the spacer, which keeps its control).
            self._place(site, [(rows[0]["sass"], 1, None)], pp=exit_pp)
            rows, placed = rows[1:], placed[1:]
        # The restore of THE UP SAVE and of THE P SAVE sits behind the branch, so at a site above
        # the block it sits between the branch and its target, and the site must go in as one
        # op: the editor fixes the branch's target when its op goes in, and refuses a row a
        # later op puts between them. A UP-save site has pinned rows among its SCHED
        # ones, so it asks for one op with a control word per row (emit._insert's
        # ``controls``). A P-save site's rows are all SCHED with the branch's attrs, so they
        # form one run and one op anyway (_check_p_save_site refuses any other shape). Below
        # the block the branch points back, and one op is harmless there.
        self._insert_grouped(site, rows,
                             ledger=[r["sass"] for r in rows], placed=placed,
                             one_op=any(r.get("up_save") for r in rows))
        if exit_pp is not None:
            # SCHED rows cost one issue gap each on the ledger; the pinned spacer its stall.
            self._add_cost(exit_pp, sum(
                VECTOR_GAP if r["control"] is None
                else int(r["control"]["stall"]) for r in rows))
        return added
