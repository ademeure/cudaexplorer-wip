"use strict";
// window.KSweepGrid: the Sweep tab's grid view (sweeppane.js, docs/WEBUI_MAP.md "Sweep"). It lays a sweep's rows out
// by the reply's `axes`: the kernel axis outermost, one grid per kernel side by side; of the other axes the first goes
// down, the second across, and a third gives one small grid per value. The values keep the reply's order. Each row goes
// into exactly one place: on each axis, the first value its `at` holds, matched with === (so `true` is never `1`), or
// by JSON text for a list or a table, which === never matches. Two values the serve keeps apart can parse into one
// in JSON (64 and 64.0), so a row takes the first. A row with no value on an axis is listed under the grids.
//
// This module only places rows. What a cell shows (the time, the speedup, the state's colour, the mark) is the pane's
// `cell` callback, and the axis names and values read as the pane's `axisName` and `valueText` say.
(function () {
  // The most axes a grid lays out besides the kernel: down, across, and one small grid per value of the third.
  const OTHER_AXES_MAX = 3;

  const esc = (s) => escHtml(s == null ? "" : s);   // fmt.js

  const isKernel = (axis) => axis.key === "function";

  /** Whether a grid view is offered for `axes`: it needs two or more axes. */
  function offered(axes) {
    return Array.isArray(axes) && axes.length >= 2;
  }

  /** Why the grid cannot lay out `axes`, as words for the switch, or "" when it can. */
  function whyNot(axes) {
    const others = (axes || []).filter((a) => !isKernel(a));
    if (others.length > OTHER_AXES_MAX)
      return `No grid: this sweep varies ${others.length} axes besides the kernel, and a grid lays out at most ` +
        `${OTHER_AXES_MAX}.`;
    return "";
  }

  // Whether a row's value `v` is the axis value `x`.
  const same = (v, x) => (v !== null && x !== null && typeof v === "object" && typeof x === "object"
    ? JSON.stringify(v) === JSON.stringify(x) : v === x);
  // The index of the first value of `axis` a row matches, or -1.
  const slot = (r, axis) => axis.values.findIndex((x) => same(r.at ? r.at[axis.key] : undefined, x));
  // The rows whose place on `axis` is its value `i`.
  const on = (rows, axis, i) => rows.filter((r) => slot(r, axis) === i);

  // One grid: `down` values as its rows, `across` values as its columns (one column when there is no across axis).
  // A cell with no row is "·", or "…" while the sweep has rows not loaded yet, which may still land there.
  function gridHtml(rows, down, across, opts) {
    const cols = across ? across.values : [undefined];
    const empty = opts.complete ? '<span class="sw-gnone">·</span>'
      : /* not a wait: an empty cell's mark while rows are unloaded, which load only when Show more is pressed */
      '<span class="sw-gnone" title="No row here among those loaded: Show more loads the rest">…</span>';
    const corner = across ? `${esc(opts.axisName(down.key))} ↓ ${esc(opts.axisName(across.key))} →`
      : esc(opts.axisName(down.key));
    const head = `<tr><th class="sw-gcorner" scope="col">${corner}</th>` +
      cols.map((v) => (across ? `<th scope="col">${esc(opts.valueText(v))}</th>` : "<th></th>")).join("") + "</tr>";
    const body = down.values.map((dv, di) => {
      const line = on(rows, down, di);
      const cells = cols.map((av, ai) => {
        const here = across ? on(line, across, ai) : line;
        return `<td class="sw-gcell">${here.length ? opts.cell(here, here.length > 1 ? "point" : "") : empty}</td>`;
      }).join("");
      return `<tr><th scope="row">${esc(opts.valueText(dv))}</th>${cells}</tr>`;
    }).join("");
    return `<table class="sw-grid"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  /** The grid view's markup: {axes, rows, cell(rows, named) -> html, axisName(key), valueText(value),
   *  kernelText(name), complete (every row of the sweep loaded)}. `named` asks the cell to name each row: "point" in a
   *  cell of two or more rows, "row" (its kernel too) in the list of rows not on the grid.
   *  Only for axes that `offered` takes and `whyNot` passes, so there is always an axis to go down. Every row shows:
   *  in its cell, or in the list of rows the grid has no place for. */
  function html(opts) {
    const axes = opts.axes;
    const kernelAxis = axes.find(isKernel);
    const [down, across, split] = axes.filter((a) => !isKernel(a));
    const kernels = kernelAxis ? kernelAxis.values : [null];
    const blocks = kernels.map((k, ki) => {
      const mine = kernelAxis ? on(opts.rows, kernelAxis, ki) : opts.rows;
      const parts = split ? split.values.map((sv, si) => ({ title: `${opts.axisName(split.key)} = ${opts.valueText(sv)}`,
                                                           rows: on(mine, split, si) }))
        : [{ title: "", rows: mine }];
      const grids = parts.map((p) => `<div class="sw-gpart">` +
        (p.title ? `<div class="sw-gpart-title">${esc(p.title)}</div>` : "") +
        gridHtml(p.rows, down, across, opts) + `</div>`).join("");
      return `<div class="sw-gblock">` +
        (kernelAxis ? `<div class="sw-gblock-title">${esc(opts.kernelText(k))}</div>` : "") +
        `<div class="sw-gparts">${grids}</div></div>`;
    }).join("");
    // a row whose value on an axis is none of that axis's values (a point whose dims never resolved) has no cell:
    // it is listed under the grids, so every row stays one press away
    const used = [kernelAxis, down, across, split].filter(Boolean);
    const placed = (r) => used.every((a) => slot(r, a) >= 0);
    const left = opts.rows.filter((r) => !placed(r));
    const unplaced = left.length ? `<div class="sw-gunplaced"><div class="sw-gpart-title">Not on the grid ` +
      `(no value on an axis)</div><div class="sw-gunplaced-cells">${opts.cell(left, "row")}</div></div>` : "";
    return `<div class="sw-grids">${blocks}</div>${unplaced}`;
  }

  window.KSweepGrid = { offered, whyNot, html, slot, OTHER_AXES_MAX };
})();
