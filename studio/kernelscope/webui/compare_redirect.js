"use strict";
// matchview.html and waveview.html: compare.html now, hash and all (a file, so the pages' CSP runs no inline
// script; the meta refresh beside it drops the hash, so this runs first).
location.replace("compare.html" + location.search + location.hash);
