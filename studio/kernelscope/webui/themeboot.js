// The theme before first paint, for index.html, guide.html and pair.html (a file, so the pages' CSP runs no inline
// script). settings.js re-applies it with the full engine. Every page reads the browser's own settings, so guide.html
// and pair.html open in the app's theme.
try { var ks = {};
  try { ks = JSON.parse(localStorage.getItem("ks:settings@1") || "{}"); } catch (e) {}   /* blocked storage still follows the OS */
  var kt = ks["ui.theme"] || getComputedStyle(document.documentElement).getPropertyValue("--theme-default").trim();
  if (kt === "system") kt = matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  if (kt && kt !== "dark") document.documentElement.setAttribute("data-theme", kt); } catch (e) {}
