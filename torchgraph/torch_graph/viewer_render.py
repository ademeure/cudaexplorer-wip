"""Single-pass template renderer for viewer_template.html (torch-free)."""

from __future__ import annotations

import re
from collections.abc import Mapping

_TEMPLATE_TOKENS: dict[str, str] = {
    "__TITLE__": "title",
    "<!--__H5WEB_BUNDLE_CSS__-->": "h5web_bundle_css",
    "<!--__TARGET_KERNELS_PANEL__-->": "target_kernels_panel",
    "<!--__H5WEB_BUNDLE_JS__-->": "h5web_bundle_js",
    "__FW_DATA_JSON__": "fw_data_json",
    "__BW_DATA_JSON__": "bw_data_json",
    "__OPT_DATA_JSON__": "opt_data_json",
    "__PRIMARY_GRAPH__": "primary_graph",
    "__TARGET_KERNELS_JSON__": "target_kernels_json",
    "__H5WEB_ENABLED__": "h5web_enabled",
    "__EMBEDDED_H5_JSON__": "embedded_h5_json",
    "__H5_NODE_MAPS_JSON__": "h5_node_maps_json",
}

_TOKEN_RE = re.compile("|".join(re.escape(tok) for tok in _TEMPLATE_TOKENS))


def render_viewer_template(template: str, fields: Mapping[str, str]) -> str:
    """Substitute viewer template sentinel tokens in a single pass."""
    return _TOKEN_RE.sub(lambda m: fields[_TEMPLATE_TOKENS[m.group(0)]], template)
