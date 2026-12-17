"""Source catalog verdicts shared by corpus indexing and release builds."""

from __future__ import annotations

import os

#: the folders under sources/ that load_source_licences reads beside sources/*.toml once sources/retired is a folder
_GROUPS = ('held', 'needs_recipe', 'proposed', 'retired')


def catalog_files(catalog_root: str | os.PathLike) -> list[tuple[str, bytes]]:
    """(path under sources/, bytes) of exactly the files load_source_licences reads: sources/*.toml and, when
    sources/retired is a folder (a linked one too), the *.toml of retired, held, proposed and needs_recipe. A digest
    of these says which catalog decided, and nothing else in the folder can change a verdict."""
    src = os.path.join(catalog_root, 'sources')
    groups = [''] + ([g for g in _GROUPS if os.path.isdir(os.path.join(src, g))]
                     if os.path.isdir(os.path.join(src, 'retired')) else [])
    files = []
    for group in groups:
        folder = os.path.join(src, group) if group else src
        for name in sorted(os.listdir(folder)):
            if name.endswith('.toml'):
                with open(os.path.join(folder, name), 'rb') as fh:
                    files.append((f'{group}/{name}' if group else name, fh.read()))
    return files


def load_source_licences(catalog_root: str | os.PathLike, *, require_source: bool = False,
                         files: list[tuple[str, bytes]] | None = None) -> dict[str, tuple]:
    """{source name: (licence, SASS may be published, successor or None)}: every catalog source in
    sources/*.toml. A release also requires redistributable.source if present. Include each
    retired name in sources/retired/*.toml: a renamed one with its successor's licence and verdict,
    a removed one with its own. A name missing here is unknown, and --redistributable drops it. A
    retired entry that does not fit raises, because the file is stale and guessing either way could
    publish a source: a renamed one whose successor is not in the catalog, a name that is already
    known or that sources/held, proposed or needs_recipe names, or a removed one with no cited
    licence, or with a true verdict under any licence but a permissive one (_PERMISSIVE). ``files`` is
    catalog_files(catalog_root) when the caller has read it already, so a digest of it and the verdicts agree."""
    import tomllib

    if files is None:
        files = catalog_files(catalog_root)
    groups = {rel.rpartition('/')[0] for rel, _ in files}

    def tables(group: str, kind: str):
        for rel, data in files:
            if rel.rpartition('/')[0] == group:
                yield from tomllib.loads(data.decode('utf-8')).get(kind, [])

    def allowed(redist: dict) -> bool:
        return (redist.get('sass') is True
                and (not require_source or redist.get('source', True) is True))

    src_dir = os.path.join(catalog_root, 'sources')
    licences: dict[str, tuple] = {}
    for source in tables('', 'source'):
        if source.get('name'):
            redist = source.get('redistributable') or {}
            licences[str(source['name'])] = (source.get('license'), allowed(redist), None)
    catalog = dict(licences)
    retired_dir = os.path.join(src_dir, 'retired')
    if 'retired' not in groups:
        return licences
    # sources a decision holds back: a retired entry must not publish one under another name's cover
    undecided = {str(source.get('name')) for group in ('held', 'proposed', 'needs_recipe')
                 if group in groups for source in tables(group, 'source')}
    for old in tables('retired', 'renamed'):
        name, successor = old.get('name'), old.get('successor')
        if not name or successor not in catalog or name in licences or name in undecided:
            raise ValueError(f'{retired_dir}: renamed {name} -> {successor} does not fit (the '
                             'successor must be a catalog source and the old name unknown)')
        licence, sass, _ = catalog[successor]
        licences[name] = (licence, sass, successor)
    for gone in tables('retired', 'removed'):
        name, licence = gone.get('name'), gone.get('license')
        redist = gone.get('redistributable') or {}
        sass = redist.get('sass') is True
        if (not name or name in licences or name in undecided or not licence
                or not gone.get('cited') or (sass and licence not in _PERMISSIVE)):
            raise ValueError(f'{retired_dir}: removed {name} does not fit (it needs an unknown '
                             'name, a cited licence, and a permissive one for a true verdict)')
        licences[name] = (licence, allowed(redist), None)
    return licences


# The licences under which a removed source's SASS may be published (sources/retired/). The catalog's
# own entries go by their verdicts, which the corpus generator's catalog validation checks.
_PERMISSIVE = frozenset({'MIT', 'BSD-2-Clause', 'BSD-3-Clause', 'Apache-2.0'})
