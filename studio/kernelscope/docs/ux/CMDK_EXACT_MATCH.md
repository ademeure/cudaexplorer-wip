# Ctrl/Cmd+K: an exact title beats enabled-ness

The command palette (`webui/cmdk.js`) normally lists an entry that cannot run after every entry that can, because a
list that opens on a command that cannot run is useless while you are searching. That order is wrong when you type a
command's exact title. The typed title says what you want, the disabled entry is the thing you named, and Enter would
otherwise run a different command. Before this rule, typing "Compare against the reference" on a GPU-free serve and
pressing Enter switched on "SASS diff against the reference".

## The rule

`rank()` sorts by these keys, in order: exact match, enabled-ness, tail entries last, score, the entries' own
`order`, kind, then the shorter title.

1. **Exact outranks everything.** An entry whose normalised title, or one of its `names`, equals the normalised query
   sorts first, before enabled-ness and score. `normTitle` lowercases, collapses runs of white space and drops a
   trailing `…` or `...`, so "settings" finds "Settings…". The scope character (`>`, `@`, `#`, `/`) is already
   stripped by `parseQuery`. An exact match counts even when the fuzzy matcher would not have listed the entry.
2. **Inside the exact group** enabled comes first, then the usual tie order. Two entries with the same title (an
   Action and a Kernel, say) keep that order.
3. **Everything else is unchanged.** Prefix and substring matches keep the old order, enabled before disabled, then
   score. A query that matches no title exactly behaves as before.
4. **Enter on a disabled row says why.** `runAt` runs nothing, flashes the row, and writes the entry's reason to the
   palette's status line (`sayWhy`, the `#cmdkWhy` live region), such as "Run: needs a GPU". The palette stays open
   and the next keystroke in the input clears the line.
5. **No new settings.** An entry that stays enabled and shows its reason as a `note` instead, as "Compare against the
   reference" now does, is an enabled exact match, which rule 1 ranks first anyway.

## Why not the alternatives

- Hiding disabled entries would lose the reason that makes the palette teach.
- Ranking disabled entries with enabled ones by score would put a disabled "Run" above an enabled "Rerun the thing"
  for the query "run", which is the case the old order protects.
- Running the next enabled match is the bug itself.
