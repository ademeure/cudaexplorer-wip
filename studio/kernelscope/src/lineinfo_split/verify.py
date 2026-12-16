"""Prove that splitting preserves instruction encodings and machine sections.

Both trees compile through one flipped proof link with identical argv, so only allowlisted
debug sections and witnessed module-id hashes may differ. Start at :func:`split_verified`
(one file) or :func:`split_tree_verified` (a project).

The code lives in four modules, and this one re-exports every name they define, so
``verify.<name>`` and ``from .verify import <name>`` work as before:

- verify_tree.py: the proofs a build runs, :func:`split_verified` and :func:`split_tree_verified`
  with its run, the linked split a phase A shares, the mirrors and the verbatim result;
- verify_equiv.py: :func:`verify_equivalence`, the comparison of two cubins, and :func:`granularity`;
- verify_salvage.py: :func:`refine_split` and the salvage cache that keeps each build's verdicts;
- verify_directives.py: reading a source's #line directives the way the preprocessor does.

The shared memo of parsed disassembly (``_RECORDS`` and the cache over it) stays here, because tests
patch its tables on this module and :func:`_init_records_table` rebinds ``_RECORDS`` here. Every name
this module imported before the split stays bound here too.

Tests patch names here. So each of the modules above reads a name a test patches through its own
``_vf()``, which looks this module up when the code runs, and a patch here reaches the code there. A
new test that patches a name here needs the same for each use of that name, or it should patch the
module that reads the name.
"""
from __future__ import annotations

import bisect  # noqa: F401 - re-exported, as is every import here this module does not read
import contextlib  # noqa: F401
import glob  # noqa: F401
import hashlib  # noqa: F401
import json  # noqa: F401
import re  # noqa: F401
import os
import shutil  # noqa: F401
import subprocess  # noqa: F401
import tempfile  # noqa: F401
import threading
import time  # noqa: F401
from collections import OrderedDict
from dataclasses import dataclass, field  # noqa: F401
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple  # noqa: F401

from rsi_core import forksafe
from rsi_core import io as _rio  # noqa: F401
from rsi_core import nvdisasm as _nvd  # noqa: F401
from rsi_core import serve_mode  # noqa: F401

from . import nvtools, product_cache, stages, toolbox  # noqa: F401
from .clang_setup import defines_to_flags  # noqa: F401
from .splitter import real_dirs, split_source  # noqa: F401
from .split_search import (memory_record, remembered_unsplit, seed_outcome, seed_plan,  # noqa: F401
                           targets_at_errors, tiers)
from .proof_link import (BuildCancelled, PROOF_LINK_PREFIX, _LIVE_PROOF_LOCKS, _check_cancel,  # noqa: F401
    PendingOriginal, compile_linked_pair, early_flip_refusal, linked_include_flags,
    linked_search_flags, mint_proof_link, original_ptx, point_proof_link, search_dirs,
    release_proof_link, sweep_stale_proof_links, BUILD_SCRATCH_PREFIXES)
from . import operation_budget as budget_clock  # noqa: F401
from .operation_budget import ToolFailure, ToolTimeout  # noqa: F401
from .verify_modid import (_DEBUG_SECTION_BASES, _LEN_INTERNAL_RE, _MODID_BODY_RE,  # noqa: F401
    _MODID_HASH_RUN_RE, _MODID_TAIL_RE, _diff_section_maps, _mask_module_ids, _masked_equal,
    _masked_section_repr, _modid_hash_proof, _modid_witness_enabled, _prove_nondet_diffs,
    _read_sections, _section_is_pathy, _section_may_differ, make_modid_witness)
from .shadow_reader import (SHADOW_READER_JOIN_GRACE_S, SHADOW_READER_JOIN_TIMEOUT_S,  # noqa: F401
    SHADOW_READER_WATCHDOG_MAX, ShadowReaderError, _ShadowReaderGuard, _bounded_join,
    _live_watchdogs, _watchdog_admit, _watchdog_live, _watchdog_lock, _watchdog_release,
    prove_reader_terminated)
from .verify_directives import (  # noqa: F401 - re-exported: verify is the seam callers and tests use
    _C_ESCAPE, _C_SIMPLE, _DIRECTIVE_TOKEN, _ID, _LINE_END, _MAY_RENUMBER, _NUMBER, _Reading, _SCAN,
    _SPLICE, _c_string, _directive_words, _directives_of, _file_bytes, _line_names_a_file, _line_runs,
    _physical_line, _readings, _repeated_run, _scan_directives, conditional_lines, has_line_directive,
    line_facts, logical_lines, moved_lines,
)
from .verify_equiv import (  # noqa: F401 - re-exported: verify is the seam callers and tests use
    EquivReport, FuncEquiv, GranularityReport, _fast_trial_identical, _join_records, _op_stopped,
    _runs_inline, _sec_in_scope, _seq, _stage_proof_pair, _start_warm_up, _stop_if_stopped, _text_rows,
    _verified_note, _verify_equivalence_inner, _warm_original_side, _wave_jobs, granularity,
    parsed_records, verify_equivalence,
)
from .verify_salvage import (  # noqa: F401 - re-exported: verify is the seam callers and tests use
    _SALVAGE_KEEP, _compiler_identity, _group_rescue, _load_salvage_cache, _prefix_sizes, _proof_hints,
    _salvage_cache_path, _salvage_entries, _salvage_keys, _salvage_seq, _save_salvage_cache,
    _sibling_salvage_cache, _statement_sigs, refine_split,
)
from .verify_tree import (  # noqa: F401 - re-exported: verify is the seam callers and tests use
    LinkedSplit, VerifiedSplit, VerifiedTreeSplit, _FastWave, _TreeVerifyRun, _WRITTEN_KEY,
    _apply_defines, _apply_mirrors, _claimed_as, _claimed_inodes, _clear_earlier_writes,
    _confirmed_stderr, _failed_stderr, _fast_trial_width, _file_sha, _line_table_misreads,
    _linked_split_key, _lookup, _mirror_misreads, _mirror_originals, _note_written, _nvcc_only_headers,
    _read_text, _read_written, _reads_hidden_options, _real_through, _result_verbatim, _same_bytes,
    _spelled_rel, _split_tree_verified, _take_phase_a_original, _tidy, _tree_digest, _tree_in_child,
    _unapply_mirrors, _under, _walk_through, _written_list, into_copy, shadow_include_flags,
    split_tree_verified, split_verified, tree_copy,
)


# Share parsed disassembly only by cubin content under one session/lock.
_RECORDS: "OrderedDict[Tuple[str, bool], list]" = forksafe.fresh(OrderedDict())
_RECORDS_LOCK = forksafe.fresh(threading.Lock())
_RECORDS_FLIGHT: Dict[Tuple[str, bool], object] = forksafe.fresh({})
_RECORDS_MAX_ROWS = int(os.environ.get("KSCOPE_RECORDS_MEMO_MAX_ROWS", "400000"))


def _init_records_table():
    global _RECORDS
    _RECORDS = forksafe.fresh(OrderedDict())
    return _RECORDS


_RECORDS_CACHE = nvtools.ListingCache(
    state_fn=lambda: (_RECORDS, _RECORDS_LOCK, _RECORDS_FLIGHT, _RECORDS_MAX_ROWS, _init_records_table)
)
