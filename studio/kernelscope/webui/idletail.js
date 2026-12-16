"use strict";
// The GPU idle window's cost line, word for word the twin of kerneltools/gpu_catalog.py:idle_tail_line, which
// KernelBox's gpu_warm replies and both CLIs print (tests/test_idle_tail_parity.py runs the two side by side). The
// words give the full bill, the container's stop time included. Every page that shows the cost
// goes through text() here, so a change of words is one change in each twin. settings.js (the Keep GPU warm row) and
// boundary.js (the GPU chip) draw it.
const IdleTail = (function () {
  // gpu_catalog.IDLE_STOP_DELAY_S: a container stops when its wait for the next input ends, about 2 to 15 s past
  // the window (studio/kernelbox/ENV_VARS.md, KBOX_TRUSTED_GPU_IDLE_S), so the bill runs this long past it on average.
  const STOP_DELAY_S = 8.5;
  // gpu_catalog.IDLE_WINDOW_FLOOR_S: Modal's shortest window, which a window of 0 or 1 s applies as.
  const FLOOR_S = 2;
  // gpu_catalog.IDLE_STOP_NOTE: how the stop time is estimated, for the help text wherever the window is set.
  const STOP_NOTE = "Modal stops the container when its wait for the next input ends, about 2 to 15 s after the " +
    `window, so the cost counts an ${STOP_DELAY_S} s average.`;
  // One run's idle tail in USD at `pricePerHour`: the window (at least the floor) plus the stop delay.
  function usd(pricePerHour, windowS) {
    return pricePerHour / 3600 * (Math.max(windowS, FLOOR_S) + STOP_DELAY_S);
  }
  // The sentence for a window of `windowS` seconds on `gpuLabel` at `pricePerHour` (null or not a number: unknown).
  // `windowLabel`, when given, names the window as the page's keep-warm choices do ("5 min"), where the CLIs and the
  // Python twin print seconds; the words are otherwise the twin's.
  function text(pricePerHour, gpuLabel, windowS, windowLabel) {
    const w = Math.trunc(Number(windowS));
    const head = w < FLOOR_S ? `lets the GPU go right after each run (Modal keeps it about ${FLOOR_S} s)`
      : `keeps the GPU warm for ${windowLabel || w + " s"} after each run`;
    const gpu = gpuLabel || "the GPU";
    if (typeof pricePerHour !== "number" || !isFinite(pricePerHour)) return `${head}: the price of ${gpu} is unknown`;
    const u = usd(pricePerHour, w);
    const cents = Math.floor(u * 100 + 0.5);    // half up, as the Python twin rounds
    const cost = u < 0.01 ? "under 0.01 USD"
      : `about ${Math.floor(cents / 100)}.${String(cents % 100).padStart(2, "0")} USD`;
    return `${head}: ${cost} each time on ${gpu}, including the container's stop time`;
  }
  return { STOP_DELAY_S, FLOOR_S, STOP_NOTE, usd, text };
})();
if (typeof module === "object" && module.exports) module.exports = IdleTail;
