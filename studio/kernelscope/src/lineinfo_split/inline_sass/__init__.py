"""Inline SASS (``__sass__`` blocks): rewrite -> compile -> match -> bind -> patch
(docs/INLINE_SASS_CONTRACT.md; §1 maps the modules). Import the module that holds a name, never the
package, so importing the package never pulls kernelbox or the ISA tools."""
