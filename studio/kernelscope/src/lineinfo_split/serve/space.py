"""What a workspace's bytes are, in the parts a person reads, and freeing the parts made again when
needed: the workspace popover and the workspace_usage and workspace_free ops.

Every byte the size rule measures (serve/usage.py) counts once, under one owner and one part, so
the parts add up to the size rule's usage. An owner is a project (its own files and its targets'
kernels), a kernel outside any project, or the workspace itself (settings, drafts of no kernel,
derived views). The parts are what a person can act on:

- ``builds``: every build's stored SASS map and cubin, and each kernel's current artifact;
- ``results``: runs with their files, captures and comparisons, all measured on a GPU;
- ``inputs``: the buffers launch plans fill (their evaluations) and data saved for them;
- ``work``: sources, plan files, patches, notes, history and everything not named below;
- ``caches``: what builds and tools keep to go faster: the product cache, build memo, shadow tree
  and the tools' memos.

``rebuild`` is, per part, the bytes made again when needed: the caches the next build makes again
(:func:`_work_part`). :func:`free` deletes exactly those, so nothing is called made again on a guess:
a file this module does not recognise is ``work``. :func:`free_old`, the owner's free of old data,
also deletes old runs, captures, versions nothing keeps, the tools' memos and kernel folders nothing
claims (only those holding nothing but build leftovers and caches), and never a source, a plan text or,
unless asked, a plan's inputs (see "freeing old data that is made again" in space_free.py). The workspace
rules (serve/space_rules.py) remove an idle
kernel's caches, build leftovers and recipe-drawn plan inputs on their own, an hour at a time.

The code lives in three modules, and this one re-exports every name they define, so ``space.<name>``
and ``from .space import <name>`` work as before:

- space_report.py: the report, what each file of a workspace is and whether a build makes it again;
- space_keep.py: what an old-data free keeps, from the plan texts, the retention rules and each
  version's file set;
- space_free.py: :func:`free`, :func:`free_old` and the batches they remove.

Tests patch names here. So each of the three modules reads a name a test patches through its own
``_sp()``, which looks this module up when the code runs, and a patch here reaches the code there. A
new test that patches a name here needs the same for each use of that name, or it should patch the
module that reads the name.
"""
from .space_report import (  # noqa: F401 - re-exported: space is the seam callers and tests use
    CACHE_FILES, ITEM_PARTS, KEPT_FAMILIES, MEMO_DEPS, MEMO_FAMILIES, OWNED_MEMOS, PARTS, PRODUCTS,
    SERVE_MEMO_NAMES, SHADOW, TOP, _ARTIFACT_MAX, _IMPORT_MEMO, _IMPORT_MEMO_MAX, _NOT_BUILDS, _PROJECT_SUFFIXES,
    _Tally, _UNKNOWN, _artifact_import, _artifact_import_of, _build_dirs, _claimed, _gunzip, _inside,
    _kernel_files, _kernel_name, _listdir, _lstat_there, _names_in, _plan_part, _project_of, _real_dir,
    _regular, _tree_build_dir, _walk, _work_part, build_dir_of, imported, project_targets, rebuildable,
    recreatable, report, serve_memo_files,
)
from .space_keep import (  # noqa: F401 - re-exported: space is the seam callers and tests use
    BUILD_FILES, COUNTS, DAY_NS, FILE_SETS_MEMO, KEPT_WHY, KINDS, LEDGER, LINES, MAX_DAYS, PLAN_HISTORY,
    _FILE_SETS_FORMAT, _FILE_SETS_MAX_BYTES, _FREE_WHAT, _ITEM_PATH, _KIND_COUNT, _MAX_READ, _Named,
    _OVERLAP, _PATH_NAME, _PYTHON_TEXTS, _READS_FILES, _RETENTION_REASONS, _RUN_ID, _RUN_IDS,
    _SETTLE_WALKS, _SHA256_HEX, _TEXT_MAX, _TEXT_SUFFIXES, _Texts, _VERSION_ID, _absent, _chunks,
    _closure, _content_id, _file_sets, _history_reads, _history_reads_rows, _history_rows, _link_sig,
    _link_unreadable, _load_file_sets, _memo_entry, _merged, _protected, _protected_stored, _read_file_set,
    _results_kept, _retained, _save_file_sets, _scratch_runs, _source_of, _still_holds, _text_names,
    _text_why, _unread_why, _versions_imported, _young_owned, fill_file_sets, old_cache, version_keeps,
)
from .space_free import (  # noqa: F401 - re-exported: space is the seam callers and tests use
    BATCH, CHANGED, IN_WRITE_S, SLOW, UNDELETED, _Budget, _Freed, _Slow, _Stopped, _TRIES, _delete_judged,
    _folder_files, _folder_kept, _folder_part, _free_folder, _free_kernel_files, _free_ledger_h5,
    _free_scratch, _free_seeds, _free_store_batch, _free_unclaimed_memos, _fresh_why, _holds_kept, _in_write,
    _keep, _kernel_old_files, _ledger_h5, _lstat_names, _named_kernels, _old_plan_inputs, _plan_scope,
    _plan_tops, _remade, _results_stay, _root_sizes, _same, _unclaimed_folders, _unlink, _version_scope,
    _versions_stay, free, free_old, lines_on, oldest_young_ns,
)
