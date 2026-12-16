"""The Welcome's film mixin for frontdoor.Door (door_film.py): the one branch of _route that answers FILM and the paths
under it, the same for every reader."""
from __future__ import annotations

import errno
import os
import stat

import door_film
import door_preview
import door_seen
from _frontdoor_consts import FILM

NO_FILM = {"error": "There is no film here."}
BUSY = {"error": "The film is busy with other viewers. Try again in a moment.", "code": "film_busy"}


class _DoorFilmMixin:
    def _film(self, path: str) -> None:
        """Answer a request of FILM or of a path under it. _route calls this before it asks who the request is from
        (_who) and before any session slides, and nothing here reads a cookie, sends a Set-Cookie or reaches a backend,
        so every reader gets the same answer. Only a guess at the owner token, in an Authorization header, is counted
        before this, as on every path (_token_try). Nor does the count of a person's actions read their cookie for it,
        since a film request is none of their actions (_no_action). Only a GET or a HEAD of exactly FILM, which names
        the film, or of FILM/<name> for a name in the table the last check made (door.film), with no query and no body,
        gets more than a refusal: the request's text is only ever a key in that table, never part of a path. Every
        answer closes its connection, and nothing of a request is read: what the client still sends of a body it
        declared is taken in and dropped before the close (_unread_closes), so a refusal reaches a client that is
        still sending. A file's GET takes one of the door's turns (door_film.Turns) after its checks and before its
        first byte, and gives it back in a finally that covers its headers too; a HEAD, a 304, a 404 and a 416 take
        none.

        Python's server answers some requests before _route runs, with none of the door's code and nothing opened:
        400 for a bad request line, 414 for a long one, 431 for long headers, 501 for a method with no do_ handler
        (TRACE) and 505 for a version it does not speak. A request that asks to be told to send its body (Expect:
        100-continue) is never told so here, since the door says it only as it reads a body (handle_expect_100). A
        two-word HTTP/0.9 GET, which no proxy in front sends, gets an answer's body with no status line or headers."""
        self._unread_closes()                    # what is left of a body is taken in before the close
        self.close_connection = True
        if self.command not in ("GET", "HEAD"):
            return self._json(405, {"error": "The film is read with GET or HEAD."}, [("Allow", "GET, HEAD")])
        if door_preview.body_length(self.headers) != 0:
            return self._json(400, {"error": "A request for the film has no body."})
        film = self.film                         # read once: a check may swap another in meanwhile (show_film)
        name = path[len(FILM) + 1:]
        if film is None or self.path != path or (path != FILM and name not in film.files):
            return self._json(404, NO_FILM)
        if path == FILM:
            return self._json(200, {"film": film.line()})
        return self._film_file(film, name)

    def _film_file(self, film: "door_film.Film", name: str) -> None:
        """One of the film's files, from the door's own copy: a 404 when a newer check removed the copy, a 503 while the
        door has no descriptor to open it with, a 304 for the ETag the browser holds, its headers for a HEAD, a 416 for
        a range past its end, else a 200 or a 206 sent under a turn (door_film.send). The copy is opened before a 304,
        so a conditional request gets what an unconditional one would of a copy that is gone."""
        size, tag = film.files[name], door_film.etag(name)
        same = [("ETag", tag), ("Cache-Control", door_film.CACHE), ("X-Content-Type-Options", "nosniff"),
                ("Cross-Origin-Resource-Policy", "same-origin")]
        about = [("Content-Type", door_film.content_type(name)), ("Accept-Ranges", "bytes")]
        try:
            fd = os.open(film.copies / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            if exc.errno in (errno.EMFILE, errno.ENFILE):
                return self._film_busy()         # no descriptor to be had now: a state that passes, as busy turns do
            return self._json(404, NO_FILM)      # a newer check removed it after this answer read its table
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size != size:
                return self._json(404, NO_FILM)
            if door_film.not_modified(self.headers.get_all("If-None-Match") or [], tag):
                return self._film_headers(304, same)
            if self.command == "HEAD":
                return self._film_headers(200, [*about, ("Content-Length", str(size)), *same])
            status, first, last = door_film.answer_range(self.headers.get_all("Range") or [],
                                                         self.headers.get_all("If-Range") or [], size, tag)
            if status == 416:
                return self._json(416, {"error": "That range starts past the end of the file."},
                                  [("Content-Range", f"bytes */{size}")])
            forwarded = (self.headers.get_all("X-Forwarded-For") or []) if self.forwarded_for else []
            network = door_seen.client_network(self.client_address[0], forwarded)
            if not self.film_turns.take(network):
                return self._film_busy()
            try:
                self.connection.settimeout(door_film.SEND_TIMEOUT_S)
                self._film_headers(status, [*about, ("Content-Length", str(last + 1 - first)),
                                            *([("Content-Range", f"bytes {first}-{last}/{size}")] if status == 206
                                              else []), *same])
                door_film.send(self.wfile.write, fd, first, last)
            except OSError:
                pass                             # the reader left, or stalled past the socket's timeout
            finally:
                self.film_turns.give(network)
        finally:
            os.close(fd)

    def _film_busy(self) -> None:
        """The film's 503, a state that passes: every turn is taken, or the door has no descriptor to open a copy."""
        return self._json(503, BUSY, [("Retry-After", "5")])

    def _film_headers(self, status: int, headers: list) -> None:
        self.send_response(status)
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
