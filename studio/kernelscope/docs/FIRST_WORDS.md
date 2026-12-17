# The first words

CUDA Explorer's first messages to a person are written in one plain text file, `webui/first_words.md`, so its owner
can change them without reading code. A release of the repo makes an edit live everywhere the message shows. The file
holds four messages, one section each, under a line `# <heading>`:

| Heading | Where it shows | Who reads the section |
|---|---|---|
| `# Welcome` | the first-run Welcome dialog, and the Help menu's **Welcome** | `welcome.js`, in the format of WELCOME.md |
| `# About` | the Help menu's **About CUDA Explorer** dialog, above the build's commit and build time | `aboutbox.js` |
| `# Login page` | the front door's sign-in page, `/_kg/login` on a studio that keeps logins | `studio/cloud/frontdoor.py` `signin_page` |
| `# Sign in to do this` | the dialog a visitor of the preview gets on pressing what needs an account, the door's refusal of that request, and the live status line's short form of it | `preview.js`, `livestatus.js`, `frontdoor.py` `Door._gate` |

Lines before the first heading are the file's own notes and show nowhere. A heading must be written exactly as in
the table, because `lineinfo_split/first_words.py` (`MESSAGES`) finds the sections by it.

The Welcome's picture line names `welcome.png`. It holds the place of the first frame on the Overview and tutorial
stages and stays visible if that frame cannot load (WELCOME.md "The films").
A Welcome without that line has no film.

## The format

Every section but the Welcome is a few `key: value` lines, a line `---`, then the message's text. A line in the keys
that starts with `#` is a note. The text below `---` takes paragraphs (a blank line between them), `**bold**`,
`` `code` `` and `[a link](url)`, where the url is a page beside CUDA Explorer's (`guide.html#ops`) or an `http(s)://`
address; any other link shows its label alone. A `:::name` block, closed by a line `:::`, is text for one case:

| Section | Keys | Blocks |
|---|---|---|
| About | `title`, the dialog's heading | none. Its text may be empty, and then the dialog shows the build's facts alone |
| Login page | `title`, the heading above the username and password | none. Its text is the hint under the form |
| Sign in to do this | `title`, the dialog's heading; `refused` and `refused-invite`, the door's refusal of the press, which a pane may show; `stopped` and `stopped-invite`, the live status line's form of it | `:::preview` for the preview of one example kernel, `:::compile-only` for a preview whose visitors may compile one file |

A key ending `-invite` is for a door whose sign-up needs an invite the visitor does not hold
(docs/VISITOR_PREVIEW.md), so it offers no Register.

The file can put no markup on a page. `first_words.py` `html()` escapes every character before it applies the forms
above, and the page sets every key's value as text. The About box adds the release's commit (short) and the time the
build was made by itself, from the deploy's stamps (`KSCOPE_RELEASE_SHA` and `KSCOPE_BUILT_AT`, read by
`lineinfo_split/build_info.py`; CHROME.md "About"), so the file never holds them.

A file that misses a message, a key or a block, holds a message twice, or gives a key a section does not take, is
refused, naming what is wrong. `extra-tests/kernelscope/test_first_words.py` holds the shipped file to that, so a broken edit fails the
tests before it can land.

## How the words reach each page

- **The page.** The serve reads the file when it serves `index.html` (again whenever the file changes) and puts the
  About's and the sign-in dialog's words in the shell's head as JSON, `<script type="application/json"
  id="ksFirstWords">`, with no `<` in it (`first_words.py` `shell_tag` and `PAGE_MESSAGES`, `serve/handler.py`
  `_maybe_serve_shell`). `first_words.js` (`window.KFirstWords`) reads it before any script that says the words, so
  they cost the page no request. The Welcome fetches the file itself as a page file, one request as `welcome.md` was
  (`welcome.js`), because the visitor preview's scan reads a page file as the repo's own bytes, and the Welcome's
  words ("password") would match a builder's JSON login in the shell. `studio/cloud/tests/test_door_first_words.py`, which
  every edit of the file runs (testing/essential.txt), holds the shell's words to what that scan passes, so an edit of
  the About or the sign-in dialog that it would refuse cannot land. A serve whose copy does not read puts the shipped
  file's words in the shell. A page with no words in its shell (a plain file server) shows an empty About title and
  sign-in dialog, and a Welcome that cannot read the file falls back to its built-in text. An overlay's file is used,
  by the shell and by the Welcome's fetch alike, only when its every message reads.
- **The door.** `frontdoor.py` reads the shipped file once, when the door starts (`FIRST_WORDS`), so a door shows a
  new text after a release restarts it.
- **The visitor preview.** The snapshot records the shell, words included, and the Welcome's fetch of the file
  (`studio/cloud/preview_build.py`), and
  `door_preview.inputs_hash` hashes every file of `webui/`, so a release that changes the file needs a new snapshot,
  which the release check asks for.
- **An overlay.** A serve whose `KSCOPE_WEBUI_OVERLAY` names a directory with its own `first_words.md` puts that
  file's words in the shell instead, when the whole file reads, and serves it at `/first_words.md`
  (WELCOME.md "Deploying one changed file"). The door never reads an overlay.

## Tests

`extra-tests/kernelscope/test_first_words.py` reads the file: every message is whole, a word changed in a copy is the word each reader
gets, a broken file is refused by name, nothing reaches a page as markup, the original words render as the code
drew them, and the shell carries the About's and the sign-in dialog's ahead of every script. `extra-tests/kernelscope/test_first_words_ui.py` shows a changed copy's
words in the Welcome, the About box (above the stamped commit and build time) and the sign-in dialog in Chromium.
`studio/cloud/tests/test_door_first_words.py` checks the door's login page. A test that checks a word of the About,
the login page or the sign-in dialog reads it from the file (`tests/kshelpers.py` `first_words`), so an edit of them is
never a change of a test. The Welcome's own tests pin its shape as before (WELCOME.md "Checks").
