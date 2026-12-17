"""Small native metadata queries for capture limits."""
from . import reading


def payload_rows(data_dir, role, kernel=None):
    """``(id, run id, created_ns, publication name, file, kernel)`` of every payload of ``role``, or of
    kernel ``kernel``'s alone, from the index alone, so a caller that needs no document reads none.
    A row's kernel is the index's own column (its owner's kernel), so a row that names none is
    never one of a kernel's."""
    where, args = "", (role,)
    if kernel is not None:
        where, args = " AND kernel=?", (role, kernel)
    with reading(data_dir) as db:
        return list(db.execute(
            "SELECT iid,json_extract(document,'$.meta.run_id'),json_extract(document,'$.created_ns'),"
            "name,json_extract(document,'$.meta.file'),kernel FROM pubs WHERE kind='payload' "
            "AND json_valid(document) AND json_extract(document,'$.meta.role')=?" + where, args))


def named_anywhere(data_dir, kind, names, after=0):
    """The ids among ``names`` (``{id: [text, ...]}``) whose item another item's document or any
    head names by one of its texts (its id, its file name). Items name each other inside their
    documents too, not only through ``comparison_refs``, so this reads every document, or only
    those published above rowid ``after`` (``ref_index.since``), and every head."""
    def like(text):
        return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    out = set()
    with reading(data_dir) as db:
        for iid, texts in names.items():
            for text in texts:
                if db.execute("SELECT 1 FROM pubs WHERE rowid>? AND NOT (kind=? AND iid=?) AND document "
                              "LIKE ? ESCAPE '\\' LIMIT 1", (after, kind, iid, like(text))).fetchone() or \
                        db.execute("SELECT 1 FROM heads WHERE document LIKE ? ESCAPE '\\' LIMIT 1",
                                   (like(text),)).fetchone():
                    out.add(iid)
                    break
    return out
