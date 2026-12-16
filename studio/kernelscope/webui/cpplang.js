// Monaco's own Monarch C++ grammar, which srcview.js deep-copies into the CUDA mode. A module script (deferred), so
// SrcView waits for the cpp-ready event; a file, so the page's CSP runs no inline script.
import * as cpp from "./vendor/monaco/esm/vs/basic-languages/cpp/cpp.js";
window.__cppLang = cpp.language; window.__cppConf = cpp.conf;
window.dispatchEvent(new Event("cpp-ready"));
