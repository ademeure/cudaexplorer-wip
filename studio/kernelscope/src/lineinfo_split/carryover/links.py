"""Relocate authored symlinks from metadata, without opening any external referent."""
from __future__ import annotations

import os
import stat

from .source import SourceError


def _inside(path, roots):
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def _parents(path):
    while path != os.path.dirname(path):
        path = os.path.dirname(path)
        yield path


class _Graph:
    def __init__(self, roots, files, links, directories=()):
        self.roots, self.files, self.links = roots, set(files), links
        self.dirs = {parent for path in files for parent in _parents(path)}
        self.dirs.update(roots)
        self.dirs.update(directories)
        self.dirs.update(parent for root in roots for parent in _parents(root))

    def walk(self, source, target, *, follow):
        current = os.path.dirname(source) if not os.path.isabs(target) else os.sep
        parts = target.split(os.sep)
        followed = 0
        while parts:
            part, *parts = parts
            if part in ('', '.'):
                continue
            if part == '..':
                current = os.path.dirname(current)
                continue
            current = os.path.join(current, part)
            if current in self.links:
                if not follow:
                    return current, parts, True
                followed += 1
                if followed > 40:
                    raise SourceError('symlink_cycle', 'an authored link has no finite carried target')
                target = self.links[current]
                parts = target.split(os.sep) + parts
                current = os.sep if os.path.isabs(target) else os.path.dirname(current)
            elif current in self.files:
                if any(parts):
                    raise SourceError('symlink_target_not_directory', 'an authored link traverses a file as a directory')
            elif current not in self.dirs:
                if _inside(current, self.roots):
                    raise SourceError('unowned_symlink_target',
                                      'an authored link names internal bytes without a carried owner: ' + source)
                # The first external component is opaque. In particular, do not collapse
                # '..' after it, because that component may itself be an external symlink.
                return current, parts, False
        return current, [], _inside(current, self.roots)


def _in_place_target(graph, source, target):
    """Refuse lost internal dependencies, allowing original dangling links.

    Only lstat/readlink metadata inside the old pair is consulted. An external
    component is opaque, so an external referent is never opened or inspected.
    """
    current = os.path.dirname(source) if not os.path.isabs(target) else os.sep
    parts, followed, uncarried = target.split(os.sep), 0, False

    def refuse():
        raise SourceError('unowned_symlink_target',
                          'an authored link names internal bytes without a carried owner: ' + source)

    while parts:
        part, *parts = parts
        if part in ('', '.'):
            continue
        if part == '..':
            current = os.path.dirname(current)
            continue
        current = os.path.join(current, part)
        if current in graph.links:
            link = graph.links[current]
        elif current in graph.files:
            if any(parts):
                return  # The original target already traverses a non-directory.
            continue
        elif current in graph.dirs:
            continue
        elif not _inside(current, graph.roots):
            if uncarried:
                refuse()
            return
        else:
            try:
                info = os.lstat(current)
            except (FileNotFoundError, NotADirectoryError):
                return  # Preserve the original dangling link text.
            uncarried = True
            if stat.S_ISLNK(info.st_mode):
                link = os.readlink(current)
            elif stat.S_ISDIR(info.st_mode):
                continue
            elif any(parts):
                return
            else:
                refuse()
        followed += 1
        if followed > 40:
            raise SourceError('symlink_cycle', 'an authored link has no finite carried target')
        parts = link.split(os.sep) + parts
        current = os.sep if os.path.isabs(link) else os.path.dirname(current)
    if uncarried:
        refuse()


def prepare(plan):
    """Propose rebased link text, then prove its current meaning from both planned graphs."""
    if not plan.symlinks:
        return
    old = plan.report.pair['from']
    new = plan.published
    entries = list(plan.workspace)
    entries.extend(entry for state in plan.kernels.values() for entry in state.files)
    destinations = {source: os.path.join(new[root], *rel.split('/')) for root, rel, source in entries}
    directories = [source for _root, _rel, source in plan.directories]
    if plan.in_place:
        before = _Graph(tuple(old.values()), destinations, plan.symlinks, directories)
        for source, target in plan.symlinks.items():
            _in_place_target(before, source, target)
        plan.link_targets.update(plan.symlinks)
        return
    places = {}
    for root, rel, source in entries + plan.directories:
        dest = os.path.join(new[root], *rel.split('/'))
        places.setdefault(source, set()).add(dest)
        parent, target = os.path.dirname(source), os.path.dirname(dest)
        while _inside(parent, old.values()):
            places.setdefault(parent, set()).add(target)
            if parent == os.path.dirname(parent):
                break
            parent, target = os.path.dirname(parent), os.path.dirname(target)

    def mapped(path):
        if not _inside(path, old.values()):
            return path
        candidates = places.get(path, ())
        if len(candidates) != 1:
            raise SourceError('ambiguous_symlink_target', 'an internal link has no unique carried location')
        return next(iter(candidates))

    before = _Graph(tuple(old.values()), destinations, plan.symlinks, directories)
    targets = {}
    for source, original in plan.symlinks.items():
        anchor, tail, _inside_pair = before.walk(source, original, follow=False)
        anchor = mapped(anchor)
        dest = mapped(source)
        if not os.path.isabs(original):
            anchor = os.path.relpath(anchor, os.path.dirname(dest))
        targets[dest] = os.path.join(anchor, *tail) if tail else anchor
    after = _Graph(tuple(new.values()), [next(iter(places[source])) for _r, _rel, source in entries], targets,
                   [next(iter(places[source])) for source in directories])
    for source, original in plan.symlinks.items():
        anchor, tail, internal = before.walk(source, original, follow=True)
        expected = os.path.join(mapped(anchor), *tail) if tail else mapped(anchor)
        dest = mapped(source)
        actual, rest, internal_after = after.walk(dest, targets[dest], follow=True)
        actual = os.path.join(actual, *rest) if rest else actual
        if expected != actual or internal != internal_after:
            raise SourceError('symlink_rebase', 'a link changes meaning when the old pair is relocated: ' + source)
        plan.link_targets[source] = targets[dest]
