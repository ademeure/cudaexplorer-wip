"use strict";
// first_words.js — window.KFirstWords: the words of the About box and the "Sign in to do this" dialog, which the owner
// writes in webui/first_words.md (docs/FIRST_WORDS.md; the Welcome fetches its own section, welcome.js). The serve puts
// them in the page shell as JSON (#ksFirstWords, lineinfo_split/first_words.py), so they cost no request. A value is
// plain text, except `html` and a block's name, whose HTML the serve made from the file with every character of it
// escaped first. A page served without them (a plain file server) has none: get() answers "".
(function () {
  let words = {};
  try {
    const el = document.getElementById("ksFirstWords");
    words = (el && JSON.parse(el.textContent)) || {};
  } catch (e) { words = {}; }
  // the words of `message` ("about", "sign-in") under `key`
  function get(message, key) {
    const m = words[message];
    return m && typeof m[key] === "string" ? m[key] : "";
  }
  window.KFirstWords = { get };
})();
