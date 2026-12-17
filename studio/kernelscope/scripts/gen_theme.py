#!/usr/bin/env python3
"""The one producer of webui/theme.css (idempotent): rewrites raw hex literals in the webui CSS
to ``var(--c<hex>)`` (comments untouched) and emits a semantic token layer per theme (dark,
light, high-contrast and the EXTRA_THEMES via ``data-theme``), one ``--c<hex>`` per base colour (a
token alias or a per-theme literal; light from a hand map plus an OKLab lightness flip, hc pushed
from dark, an extra theme re-hued from its tone's reference theme), and alpha tints as
``color-mix`` of their base so custom colours reach every tint.

Run ``python3 scripts/gen_theme.py`` from studio/kernelscope; tests/test_settings_ui.py pins
"no raw hex". Never hand-edit theme.css.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

WEBUI = Path(__file__).resolve().parent.parent / "webui"


def css_files() -> list[str]:
    """Every webui stylesheet excluding the generated theme.css, sorted deterministically."""
    return sorted(p.name for p in WEBUI.glob("*.css") if p.name != "theme.css")


VARREF_RE = re.compile(r"var\(--c([0-9a-f]{6}|[0-9a-f]{8})\)")

# The theme a browser with none saved starts on: "dark"; "system", which follows the OS,
# was the default before. A picked theme wins. Reaches theme.css
# (`--theme-default`, read early in <head>, no flash) and theme_tokens.js (settings.js).
DEFAULT_THEME = "dark"

# token -> dark value; a base hex equal to it aliases the token, so editing the token recolours
# every rule and tint that used the hex
SEMANTIC_DARK = {
    "bg":      "#0e1116",   # page background
    "bg2":     "#0d1117",   # inset background (inputs, code chips)
    "panel":   "#161b22",   # pane chrome / header background
    "chip":    "#21262d",   # chip / raised element background
    "border":  "#2d333b",   # primary border
    "fg":      "#c9d1d9",   # primary text
    "muted":   "#848f9b",   # secondary text (4.5:1 on every dark surface, chip included)
    "muted2":  "#8b949e",   # tertiary text
    "accent":  "#539bf5",   # links, focus, selection accents
    "info":    "#79c0ff",   # informational blue (register names, facts)
    "info2":   "#6cb6ff",   # lighter info blue
    "ok":      "#3fb950",   # success green
    "ok2":     "#2ea043",   # success green (fills/borders)
    "warn":    "#e3b341",   # warning amber
    "warn2":   "#d29922",   # warning amber (deeper)
    "busy":    "#ff7a3d",   # an op in flight: red-orange, apart from warn's amber and bad's red (busy.css)
    "bad":     "#f9625b",   # error red (4.6:1 on its own 16% tint; was #f85149, 4.3 on the panel)
    "bad2":    "#ff7b72",   # error red (lighter, NaN/Inf)
    "purple":  "#bc8cff",   # dtype/purple family
    "purple2": "#d2a8ff",
    "pink":    "#f778ba",   # CUDA keywords (Monaco), pink accents
    "cyan":    "#39c5cf",   # cyan accents
    "hl":      "color-mix(in srgb, var(--hlborder) 20%, transparent)",  # active-row fill
    "hlborder": "#ffd33d",  # the active-row highlight ring
    "parttint": "#6e7b8b",  # split-part marker tint
}

TOKEN_DESC = {
    "bg": "page background",
    "bg2": "inset background (inputs, code chips)",
    "panel": "pane headers and chrome",
    "chip": "chips and raised elements",
    "border": "borders and dividers",
    "fg": "primary text",
    "muted": "secondary text",
    "muted2": "tertiary text",
    "accent": "links, focus rings, selection accents",
    "info": "informational blue (register names, facts)",
    "info2": "lighter informational blue",
    "ok": "success green",
    "ok2": "success green (fills and borders)",
    "warn": "warning amber",
    "warn2": "deeper warning amber",
    "busy": "an op in flight (the top bar, the busy chip, busy lines)",
    "bad": "error red",
    "bad2": "lighter error red (NaN / Inf)",
    "purple": "purple family (dtype chips, opcodes)",
    "purple2": "lighter purple",
    "pink": "pink accents (CUDA keywords)",
    "cyan": "cyan accents",
    "hlborder": "active-row highlight ring (the fill is derived from it)",
    "parttint": "split-part marker tint",
}

# token -> light value. The light theme is white pane cards set into a cool slate frame (the top bar, the tab row and
# the sashes, HAND_LIGHT 263241/202a36), each pane head tinted with its own identity hue (PANE_IDENTITY_LIGHT), and
# one vivid indigo accent for actions and selection. The text greys hold 4.5:1 on the slate frame too.
SEMANTIC_LIGHT = {
    "bg":      "#ffffff",
    "bg2":     "#f5f7fa",   # inset (inputs, code chips): a near-white of the slate hue, was #f6f8fa
    "panel":   "#fafbfc",   # popovers, dialogs and sticky bars; pane heads redefine it to their identity tint
    "chip":    "#e9ecf2",   # raised chips: cool grey (was #eaeef2)
    "border":  "#d3d8e1",   # cool hairline (was #d0d7de)
    "fg":      "#1a2230",   # slate ink: 15.9:1 on white, 11:1 on the frame (was #1f2328)
    "muted":   "#4d5869",   # 7.2:1 on white, 5.0:1 on the frame (was #57606a)
    "muted2":  "#515c6c",   # >= 4.5:1 on bg, bg2, panel, chip and the frame (4.7:1) (was #636b74, 3.9:1 on the frame)
    "accent":  "#4f46e5",   # vivid indigo: 6.3:1 on white, 5.0:1 on its own 15 % tint (was #0860ca)
    "info":    "#0550ae",   # cobalt for facts, register names and links, clearly apart from the indigo accent: 7.6:1
                            # on white, 5.0:1 on the frame
    "info2":   "#0059bc",   # text blue, 4.6:1 on its own tint (was #218bff, 3.4:1 on white)
    "ok":      "#166c2f",   # text green: 4.6:1 on its own 16% tint too (badges, the Tooltips pill); was #1a7f37
    "ok2":     "#2da44e",
    "warn":    "#805500",   # 4.6:1 on its own 16% tint (was #9a6700)
    "warn2":   "#bf8700",
    "busy":    "#9e3a0c",   # 4.7:1 on its own 16% tint on the panel
    "bad":     "#b11d27",   # 4.6:1 on its own 16% tint (was #cf222e, 4.2)
    "bad2":    "#e5484d",
    "purple":  "#804dde",
    "purple2": "#6639ba",
    "pink":    "#bc3887",
    "cyan":    "#1a777e",
    "hl":      "color-mix(in srgb, var(--hlborder) 30%, transparent)",
    "hlborder": "#d4a72c",
    "parttint": "#8c959f",
}

# High contrast, for accessibility: black page, white text, every secondary text at 7:1 or more, borders and rules a light
# grey (>= 3:1 on black, _hc_dark's line rule), and bright status colours.
SEMANTIC_HC = {
    "bg":      "#000000",
    "bg2":     "#050608",
    "panel":   "#090b0f",
    "chip":    "#1c222b",
    "border":  "#8b96a5",
    "fg":      "#ffffff",
    "muted":   "#ccd4de",
    "muted2":  "#c2cbd6",
    "accent":  "#6cc4ff",
    "info":    "#9dd4ff",
    "info2":   "#b0ddff",
    "ok":      "#5ff07c",
    "ok2":     "#39d353",
    "warn":    "#ffd24a",
    "warn2":   "#f0b72f",
    "busy":    "#ff9a52",
    "bad":     "#ff7d7a",
    "bad2":    "#ff9d95",
    "purple":  "#d8b4ff",
    "purple2": "#e4c8ff",
    "pink":    "#ff9fd2",
    "cyan":    "#6ee8f0",
    "hl":      "color-mix(in srgb, var(--hlborder) 25%, transparent)",
    "hlborder": "#ffe14d",
    "parttint": "#a7b3c2",
}

# The themes beside dark, light and hc, of which dark stays the default. Each is data, with no code of its own:
#   tone    a dark or a light page. The tone picks the reference theme every other colour derives from (dark's own
#           hexes, or light's values, with light's rules and lit rows), and it is what a consumer with only a dark and a
#           light look reads (the heat washes, the ISA Atlas, H5Web, Monaco's base theme).
#   grey    (OKLab hue in degrees, chroma): the hue every grey of the reference theme takes (derived_value).
#   tokens  the semantic tokens, every key of SEMANTIC_DARK; the settings dialog edits them as it does dark's. A theme
#           may also name `action`, the colour of a pane's one primary action (Build, the Atlas's Apply; toolbar.css),
#           which is --ok, green, where a theme names none; and `selection`, the background of selected page text,
#           which is the browser's own where a theme names none. Selected text on it takes --fg, because a muted ink
#           on a 30 % accent wash falls under 4.5:1. The rule sits inside :where() so a component's own ::selection
#           (the Source pane's early view paints Monaco's) still wins.
#   edge    light tone only: the 1 px edge round a pane card on the frame (LIGHT_RULES' --pane-edge).
EXTRA_THEMES = {
    # Paper: a warm cream page in a sand frame, sepia ink and an ink-blue accent, for long reading in daylight.
    "paper": {"tone": "light", "grey": (75, 0.022), "edge": "#c9bba2", "tokens": {
        "bg":      "#fbf8f1",
        "bg2":     "#f5f0e5",
        "panel":   "#fcfaf5",
        "chip":    "#ede6d8",
        "border":  "#dcd2c0",
        "fg":      "#2e261c",
        "muted":   "#5c5145",
        "muted2":  "#5f5448",
        "accent":  "#22589e",
        "info":    "#0d6273",
        "info2":   "#1a5f85",
        "ok":      "#2e6a1d",
        "ok2":     "#4d9a2b",
        "warn":    "#7a5100",
        "warn2":   "#b8861a",
        "busy":    "#983a0e",
        "bad":     "#a91f2b",
        "bad2":    "#d9464f",
        "purple":  "#7743b5",
        "purple2": "#5f3597",
        "pink":    "#a23173",
        "cyan":    "#0f6a72",
        "hl":      "color-mix(in srgb, var(--hlborder) 30%, transparent)",
        "hlborder": "#c99a2e",
        "parttint": "#9a8f80",
    }},
    # Dusk: plum surfaces you see at a glance (OKLCH hue 322, chroma 0.045 to 0.07), pink-white text, a coral accent
    # (and so coral links, focus rings, selection, pane heads and Build), mint, lilac and gold beside it.
    "dusk": {"tone": "dark", "grey": (322, 0.055), "tokens": {
        "bg":      "#210f23",
        "bg2":     "#1b0c1e",
        "panel":   "#2d1630",
        "chip":    "#3d2241",
        "border":  "#56365a",
        "fg":      "#f2e2f0",
        "muted":   "#c0a6c1",   # 4.5:1 on the command palette's chosen row too (15 % coral over the chip)
        "muted2":  "#c3a9c4",
        "accent":  "#ff8c70",
        "info":    "#9fb9fc",
        "info2":   "#abc3ff",
        "ok":      "#5cdda5",
        "ok2":     "#2aa776",
        "warn":    "#f1c961",
        "warn2":   "#d9a440",
        "busy":    "#fca34d",
        "bad":     "#fc6983",
        "bad2":    "#ff909c",
        "purple":  "#cca3fc",
        "purple2": "#ddc1ff",
        "pink":    "#fe86c2",
        "cyan":    "#59d6dd",
        "hl":      "color-mix(in srgb, var(--hlborder) 20%, transparent)",
        "hlborder": "#fdbf89",
        "parttint": "#85698a",
        "action":  "var(--accent)",
        "selection": "color-mix(in srgb, var(--accent) 30%, transparent)",
    }},
    # Ember: warm charcoal like banked coals (hue 60, chroma 0.02 to 0.034), cream text, an amber accent (and so amber
    # links, focus rings, selection, pane heads and Build), copper, leaf green and sky beside it.
    "ember": {"tone": "dark", "grey": (60, 0.034), "tokens": {
        "bg":      "#1e150e",
        "bg2":     "#19110b",
        "panel":   "#291e15",
        "chip":    "#382b20",
        "border":  "#534133",
        "fg":      "#f0e5d2",
        "muted":   "#c1af9a",   # 4.5:1 on the command palette's chosen row too (15 % amber over the chip)
        "muted2":  "#c5b39e",
        "accent":  "#faab3f",
        "info":    "#84c9e5",
        "info2":   "#96d2ea",
        "ok":      "#92d36c",
        "ok2":     "#689d48",
        "warn":    "#eadb64",
        "warn2":   "#d2b63c",
        "busy":    "#f97c3d",
        "bad":     "#ff756e",
        "bad2":    "#ff8d85",
        "purple":  "#db9fe9",
        "purple2": "#eabdf4",
        "pink":    "#f691ba",
        "cyan":    "#69d5d5",
        "hl":      "color-mix(in srgb, var(--hlborder) 20%, transparent)",
        "hlborder": "#f5cb70",
        "parttint": "#847060",
        "action":  "var(--accent)",
        "selection": "color-mix(in srgb, var(--accent) 30%, transparent)",
    }},
}
# every theme's tone, in the order the producer writes them
TONE = {"dark": "dark", "light": "light", "hc": "dark", **{n: t["tone"] for n, t in EXTRA_THEMES.items()}}
LIGHT_TONE = [n for n, tone in TONE.items() if tone == "light"]
# dark's accent blue in its other strengths (button and selection fills, link and focus blues, the navy washes behind
# an active part): in an extra theme they take that theme's accent hue at their own lightness and chroma
ACCENT_FAMILY = ("1f6feb", "58a6ff", "388bfd", "8ab4ff", "173a5e", "204b76", "284a74", "14243a", "315f8c")
# A reference colour is a grey, which takes the theme's own grey hue, when its OKLab chroma is under NEUTRAL_MAX_C, or
# under GREY_MAX_C at most GREY_HUE_SPAN degrees from the reference theme's grey hue (its --muted). A dim status wash
# (a dark green, red or olive behind a row or banner) has as little chroma as a grey, but keeps its own hue.
NEUTRAL_MAX_C = 0.01
GREY_MAX_C = 0.05
GREY_HUE_SPAN = 45
# the 1 px edge round a pane card on light's slate frame (LIGHT_RULES' --pane-edge)
LIGHT_PANE_EDGE = "#b9c3d0"

# base hexes that were a token's dark value and still name it after the token moved
LEGACY_ALIASES = {
    "768390": "muted",    # --muted's dark value until the 4.5:1 bump (2026-10-03)
    "f85149": "bad",      # --bad's dark value until the 4.6:1-on-tint bump (2026-10-03)
}

# hand LIGHT values where the auto flip goes wrong (mostly dark navy fills that must stay quiet)
HAND_LIGHT = {
    "1f6feb": "#4f46e5",   # button/hover/selection fills: the indigo accent, so every selection tint is one hue
    "58a6ff": "#4f46e5",   # link and focus blue: the indigo accent
    "8ab4ff": "#4338ca",   # link text: deep indigo, 7.9:1 on white
    "388bfd": "#4f46e5",   # a border and a checkbox and toggle accent-colour: the one indigo (never text)
    "ffa657": "#b35900",   # Monaco type orange
    "f0883e": "#bc4c00",
    "f28d33": "#bc4c00",
    "ec8e2c": "#b35900",
    "e5534b": "#cf222e",
    "ff9aa5": "#c21e2c",
    "ffa198": "#c21e2c",
    "ff8c86": "#b11d27",   # error ink on the red banner title chip / pill (was #cf222e: 3.6:1 on the tint)
    "56d364": "#1a7f37",
    "7ee787": "#116329",
    "aff5b4": "#dafbe1",
    "ffd7a3": "#7d4e00",   # variant banner name
    "ffe3a3": "#7d4e00",
    "e8d3a3": "#7d4e00",
    "17130a": "#fff8e5",   # variant banner background
    "bb8000": "#9a6700",   # vb-tag family base (alpha variants follow)
    # the value-trace legend (valtrace_defuse.css .sw.grad, .swmax, .swmin) explains cells painted in true viridis
    # in every theme (waveform.js, app_traces.js), so its five stops keep their own colours in light too
    "440154": "#440154",
    "3b528b": "#3b528b",
    "21918c": "#21918c",
    "5ec962": "#5ec962",
    "fde725": "#fde725",
    "f0b429": "#9a6700",
    "f0c75e": "#9a6700",
    "f0cb6a": "#9a6700",
    "d9a441": "#9a6700",
    "e0736d": "#cf222e",
    "8f2d3c": "#ffdce0",   # bad-cell fill: light red wash
    "8957e5": "#8250df",
    "cf6bf0": "#8250df",
    "b48ef0": "#8250df",
    "a6b56b": "#4d6b1f",   # speculative olive
    "566072": "#6e7781",
    "6e7b8b": "#8c959f",
    "5a6472": "#b4bcc6",   # the SASS pane's optional column separators: thin, clear on rows and cards
    "f25555": "#9c0f3f",   # the pipe column's fma-dual: crimson, apart from fma-heavy's rust and the tensor pink
    # light contrast fixes (tests/test_theme_contrast.py): surfaces and inks the flip got wrong
    "12251a": "#e3f4e8",   # .diffbanner.ok surface: a green wash (was #b4c4b9)
    "b9f5c9": "#0f5323",   # .diffbanner.ok text: deep green, ~8:1 on the wash (was #dafbe1, 1.6:1)
    "2a1418": "#fce8ea",   # .diffbanner.bad / mismatch pill surface: a red wash (was #d5bec1)
    "10141c": "#f5f7fa",   # wave-note / stderr / hatch ground: the same near-white (was #caced7)
    "10141b": "#f5f7fa",   # .sbcard (SASS block card) surface: near-white, not a grey slab (was #cacfd6)
    "06101f": "#ffffff",   # text on the accent fill (.lat-lg-crit): white (was #c9d5e5)
    # the app frame: the pane sashes and the workspace behind the panes (panes_dock.css, their only uses) are the
    # frame's slate, so the white panes read as cards set into it; LIGHT_FRAME gives the top bar and the tab row the
    # same colour
    "263241": "#cfd7e2",   # column sash: 1.45:1 against the white cards (was #e1e6ec)
    "202a36": "#cfd7e2",   # row sash and the panes' backing (was #e1e6ec)
    "526175": "#aab4c3",   # the grip on a sash and scrollbar thumbs: seen on the frame, not a blot (auto was #bbc3cf)
    "ffffff": "#1f2328",   # pure white text -> near-black in light
    "000000": "#64748b",   # scrims and shadows: a cool slate on light (black at 45-80 % turned the page muddy), so a
                           # modal's veil is the frame's hue
    "f0a868": "#d9570a",   # the Source pane's identity colour: PANE_IDENTITY_LIGHT's orange (was #bc4c00)
    # Fills whose ink (a near-black that flips light, or a light one that flips dark) the role map leaves unreadable:
    "ff8189": "#6c1d27",   # the trace-diff banner's jump button on hover, under its light ink #dfc6c7: 7.1:1
    "46617f": "#7a8ea6",   # the Issue pane's "stall (exact)" chip under its dark ink #13191f: 5.3:1 (and the stall bar)
}


# Each pane's identity in light: (selectors, hue, ink, head tint). The hue draws the pane head's 2 px top stripe, the
# tab row's dot and the active tab's tint and 2 px underline; it is >= 3:1 on white. The ink is the
# pane's text colour on those tints (the pane title, the active tab's label), >= 4.8:1 on them. The head tint is the
# hue's share of the head's wash, set per hue so every head reads at about the same weight (a light green needs more
# than a strong pink, and the Execution pink stays clear of the red of an error).
PANE_IDENTITY_LIGHT = {
    "source":    (("#srcPane", "#editorPane", '.pill-wrap[data-pane="orig"]', '.pill-wrap[data-pane="editor"]'),
                  "#d9570a", "#a63f00", "8%"),
    "sass":      (("#sassPane", '.pill-wrap[data-pane="sass"]'), "#1a8f4a", "#11713a", "14%"),
    "execution": (("#outputPane", '.pill-wrap[data-pane="output"]'), "#e0338a", "#b0186a", "6%"),
    "atlas":     (("#atlasPane", '.pill-wrap[data-pane="atlas"]'), "#8b5cf6", "#6d3fd6", "10%"),
    "bindings":  (("#regPane", '.pill-wrap[data-pane="regs"]'), "#a347d6", "#8a2fc0", "9%"),
    "split":     (("#splitPane", '.pill-wrap[data-pane="split"]'), "#a87200", "#7f5300", "9%"),
    "ptx":       (("#ptxPane", '.pill-wrap[data-pane="ptx"]'), "#2f7fe0", "#1d5fc4", "9%"),
    "issue":     (("#latPane", '.pill-wrap[data-pane="lat"]'), "#0b8a96", "#0b6b75", "9%"),
}
# the light frame: the top bar and the tab row take the sashes' slate (HAND_LIGHT 263241), so the frame is one colour
LIGHT_FRAME = "var(--c263241)"
# a pane card's corner radius on the frame
PANE_RADIUS = "8px"
# a pane head's identity tint, and the tint, border and underline of the tab row's open tab
_HUE = "var(--pane-accent, var(--accent))"
_INK = "var(--pane-ink, var(--fg))"
# The SASS diff rows in light: (kind of change, the bar's colour, the tint's share). Every tint keeps the row at
# luminance >= 0.84, so muted2 reads 4.5:1 on it. Moved rows are teal, apart from the indigo selection and lit row.
SASS_DIFF_LIGHT = (("add", "var(--ok2)", "14%"), ("del", "var(--bad2)", "12%"),
                   ("moved", "var(--cyan)", "11%"), ("regs", "var(--warn2)", "15%"))
# the row states whose own background wins on a diff row, as each does over sassflow.css's diff tints in dark: the
# Warp timeline's inserted row (outputpane.css), the register flow's def, uses and live range (sassflow.css), the find
# cursor (sassfind.css), a stage group (chrome_panes.css), an NCU hot row (ncusource.css) and the def-use marks, which
# clear the tint (patch_views.css). Inside :where(), so the exclusions add no specificity: a diff rule stays (1,4,0),
# and the hover wash (sassedit.css, also (1,4,0) and later in the page) still wins on a hovered row. Chained :not()s,
# because the emitter splits a selector list on its commas. The agent's flash (filewatch.css .pair-flash) is left out:
# its animation beats any rule while it runs, and the class stays on for seconds after it. Under reduced motion its
# still tint is an @media rule, which the emitter cannot write, so filewatch.css gives that rule a light selector
# that outranks this one, except on a hovered live row, where the hover wash wins as it does in dark.
SASS_ROW_STATES = (":where(:not(.kt-ins):not(.lvx-last):not(.lvx-prod):not(.lvx-cons):not(.lv-mark):not(.sfind-cur)"
                   ":not(.ss-grp):not(.ncu-hot-row):not(.dfx-prod):not(.dfx-cons))")
# every row highlight with an !important background, which drops a diff row's bar when column lines are off: the lit
# row (sassedit.css), the hovered part and its reads, writes and finds (panes_dock.css), the latency and Timeline
# marks (latency.css), a pipeline chip's row (sasspipe.css) and the scoreboard focus (sbfocus.css). The column-lines
# bar leaves them too, so both modes agree.
SASS_ROW_HIGHLIGHTS = (":where(:not(.ll-hi):not(.lp-hi):not(.lp-cur):not(.lp-read):not(.lp-readby):not(.lp-fi)"
                       ":not(.lp-ff):not(.lp-cse):not(.lat-hl):not(.kt-hl):not(.kt-hov):not(.kt-prod):not(.kt-prod-pin)"
                       ":not(.sp-lit):not(.sbf-wait):not(.sbf-set):not(.sbf-ord))")


# Light-only rules the per-colour map cannot reach (ok2 as a fill, dark-only literals in JS
# sheets), under `:root[data-theme="light"]` and every other light-tone theme's selector (LIGHT_TONE);
# light text needs 4.5:1 (tests/test_theme_contrast.py).
LIGHT_RULES = [
    # the S/Y "no stall" tier: ok2 is the fill green, the text green is --ok
    ("#sass .cgs.cg-fast, .sc-key .cgs.cg-fast", "color: var(--ok);"),
    ("#latCtl .lat-modes, #latCtl .lat-lvls", "border-color: var(--border); color: var(--muted);"),
    ("#latCtl .lat-modebtn, #latCtl .lat-lvlbtn", "background: var(--chip); color: var(--muted);"),
    ("#latCtl .lat-modebtn.on, #latCtl .lat-lvlbtn.on", "background: var(--accent); color: var(--bg);"),
    ("#latCtl .lat-lvlbtn.on.whatif",
     "background: color-mix(in srgb, var(--warn) 8%, var(--bg)); color: var(--warn); outline: 1px solid var(--warn2);"),
    # Pane identity: every pane and its tab carry their own hue and ink (PANE_IDENTITY_LIGHT).
    *[(", ".join(sels), f"--pane-accent: {hue}; --pane-ink: {ink}; --pane-tint: {tint};")
      for sels, hue, ink, tint in PANE_IDENTITY_LIGHT.values()],
    # Three surface levels: the slate frame (the top bar, the tab row and the sashes between panes), white pane cards
    # with rounded corners set into it, and identity-tinted pane heads. The chips and keys on the frame are white
    # (--ch-soft), and a status pill's tint is mixed over white rather than over the slate, so its ink keeps 4.5:1
    # (the ✓ and "SASS differs" badges and a hang chip read 4.0:1 over the frame).
    ("body.lp > header, body.lp .pane-bar",
     f"background: {LIGHT_FRAME}; --ch-soft: var(--bg); "
     "--c2ea04326: color-mix(in srgb, var(--ok2) 15%, var(--bg)); "
     "--cf8514926: color-mix(in srgb, var(--bad) 15%, var(--bg)); "
     "--c539bf526: color-mix(in srgb, var(--accent) 15%, var(--bg)); "
     "--cbb800033: color-mix(in srgb, var(--cbb8000) 20%, var(--bg));"),
    ("body.lp > header", "border-bottom-color: color-mix(in srgb, var(--fg) 14%, var(--c263241));"),
    # the tab row runs straight into the cards, with no line of its own
    ("body.lp .pane-bar", f"border-bottom-color: {LIGHT_FRAME};"),
    # the Tooltips pill and the tab row's focus chip: their tints over white too (4.35 and 4.4:1 over the frame)
    (".hdr-tips[aria-pressed]", "background: color-mix(in srgb, var(--kts) 9%, var(--bg));"),
    ("body.lp .pb-focus-chip", "background: color-mix(in srgb, var(--warn) 8%, var(--bg));"),
    # and the tab row's CUDA-trace scope chip (chrome.css #pb-valcap), 3.8 and 3.95:1 with its tint over the frame
    ("#pb-valcap.vc-partial", "background: color-mix(in srgb, var(--warn) 10%, var(--bg));"),
    ("#pb-valcap.vc-whole", "background: color-mix(in srgb, var(--ok) 10%, var(--bg));"),
    # A pane is a card: its top corners are rounded where it hangs from the frame (a pane scrolls, so its own overflow
    # clips its head and body; square bottoms leave no slate notch at the window's edge), with a crisp 1 px edge just
    # outside it. The edge is an outline, which follows the radius and leaves the head's identity stripe whole, where
    # an inset shadow would be covered by the pane's own head and editor; a flashing pane keeps its accent outline.
    (".pane", f"border-radius: {PANE_RADIUS} {PANE_RADIUS} 0 0;"),
    (".pane:not(.pane-flash)", "outline: 1px solid var(--pane-edge); outline-offset: 0;"),
    # A pane head is a wash of its pane's hue (--pane-tint, per hue) under a full-strength 2 px stripe, with a
    # hairline of the hue under it. --panel is redefined on the head, so its sticky parts (the window buttons, the
    # menu) take the wash.
    (".pane > h2.pane-head",
     f"--panel: color-mix(in srgb, {_HUE} var(--pane-tint, 9%), var(--bg)); background: var(--panel); "
     f"border-top-color: {_HUE}; box-shadow: inset 0 -1px 0 color-mix(in srgb, {_HUE} 30%, var(--border));"),
    (".pane > h2.pane-head > .pane-title", f"color: {_INK};"),
    # a maximised or focused pane: a quiet frame in its hue, not a full-strength outline round the viewport
    (".pane.pane-focused", f"box-shadow: inset 0 0 0 1px color-mix(in srgb, {_HUE} 35%, var(--border));"),
    # The tab row: an open pane's tab is a light tint of its hue with its ink and a 2 px underline in the hue, so
    # the tab and its pane read as one thing. A maximised pane's amber tab and a not-ready dashed tab keep theirs.
    ("body.lp .pane-bar .pane-pill.on:not(.focused)",
     f"color: {_INK}; background: color-mix(in srgb, {_HUE} 11%, var(--bg)); "
     f"border-color: color-mix(in srgb, {_HUE} 40%, var(--bg)); box-shadow: inset 0 -2px 0 {_HUE};"),
    ("body.lp .pane-bar .pane-pill.on:hover:not(.focused)",
     f"background: color-mix(in srgb, {_HUE} 16%, var(--bg));"),
    # a maximised pane's tab keeps its identity, a step stronger; the amber stays on the tab row's restore chip
    ("body.lp .pane-bar .pane-pill.on.focused",
     f"color: {_INK}; background: color-mix(in srgb, {_HUE} 18%, var(--bg)); border-color: {_HUE}; "
     f"box-shadow: inset 0 -2px 0 {_HUE};"),
    ("body.lp .pane-bar .pane-pill.on.pill-setup",
     "color: var(--muted); background: transparent; box-shadow: none; "
     "border-color: color-mix(in srgb, var(--muted) 60%, transparent);"),
    # the Execution pane's selected tab is white on its tinted head, in the pane's ink, with the hue under it
    ("#outputPane > h2.pane-head .op-tabbtn.op-on",
     f"background: var(--bg); color: {_INK}; border-color: color-mix(in srgb, {_HUE} 35%, var(--border)); "
     f"box-shadow: inset 0 -2px 0 {_HUE};"),
    # a choice in a segmented control (compare, the input set, used / live / all) is an accent tint with an accent
    # border and ink, so solid indigo is kept for a pane's one primary action
    ("#exTop .lx-seg > label:has(> input:checked)",
     "background: color-mix(in srgb, var(--accent) 14%, var(--bg)); border-color: var(--accent); color: var(--accent);"),
    ("#livebar .lv-mode[aria-pressed=\"true\"]",
     "background: color-mix(in srgb, var(--accent) 14%, var(--bg)); color: var(--accent);"),
    # the Execution verbs are white keys, so only the Ctrl+Enter verb (.lx-last, accent tint) stands out; a filled
    # grey "build" read as the selected one
    ("#exTop .lx-bar", "--ch-soft: var(--bg);"),
    # A pane's one primary action (Build, the Atlas's Apply, the welcome's first action) is a solid indigo button:
    # the accent marks actions everywhere, and green stays the SASS pane's identity. toolbar.css styles #edGo by
    # id, so these selectors carry the id too.
    ("#edGo.ed-go:not(:disabled), #atlasPane .atl-primary:not(:disabled), .ks-welcome-actions .ed-go",
     "background: var(--accent); border-color: var(--accent); color: var(--bg);"),
    ("#edGo.ed-go:hover:not(:disabled), #atlasPane .atl-primary:hover:not(:disabled), .ks-welcome-actions .ed-go:hover",
     "background: color-mix(in srgb, var(--accent) 82%, var(--fg)); border-color: var(--accent); color: var(--bg);"),
    # the welcome card's "Got it" is its primary action too; its focus ring stands off the fill
    (".ks-wc-ok", "background: var(--accent); border-color: var(--accent); color: var(--bg);"),
    (".ks-wc-ok:hover", "background: color-mix(in srgb, var(--accent) 82%, var(--fg));"),
    (".ks-wc-ok:focus-visible", "outline-offset: 2px;"),
    # the SASS diff legend chips in the head take their rows' colours (rescheduled amber, moved teal)
    (".sd-c-add", "color: var(--ok); border-color: color-mix(in srgb, var(--ok2) 60%, transparent);"),
    (".sd-c-del", "color: var(--bad); border-color: color-mix(in srgb, var(--bad2) 60%, transparent);"),
    (".sd-c-regs", "color: var(--warn); border-color: color-mix(in srgb, var(--warn2) 60%, transparent);"),
    (".sd-c-moved",
     "color: color-mix(in srgb, var(--cyan) 80%, var(--fg)); border-color: color-mix(in srgb, var(--cyan) 60%, transparent);"),
    # SASS diff rows (SASS_DIFF_LIGHT): a clean tint and a 3 px bar in the change's colour on the left edge, drawn as a
    # background layer so a row's own box-shadow marks still show. A row in a state of its own keeps that state's tint
    # (SASS_ROW_STATES), as it did when the diff tints were only sassflow.css's.
    *[(f"#sass .row.sd-{kind}{SASS_ROW_STATES}",
       f"background: linear-gradient(90deg, {colour} 3px, transparent 3px) "
       f"color-mix(in srgb, {colour} {tint}, transparent);") for kind, colour, tint in SASS_DIFF_LIGHT],
    # With column lines on, sassflow.css's #sass.sc-lines rule swaps an instruction or reference row's background image
    # for the separators (!important), so on those rows the bar joins them as a layer of its own. A label in the
    # current listing draws no separators, as in dark (one only in the reference is a .sd-ref row and draws them, as in
    # dark), and a highlighted row no bar, with column lines on or off.
    *[(f"#sass.sc-lines .row.sd-{kind}{row}{SASS_ROW_STATES}{SASS_ROW_HIGHLIGHTS}",
       f"background-image: linear-gradient(90deg, {colour} 3px, transparent 3px), var(--sc-seps, none) !important;")
      for kind, colour, _ in SASS_DIFF_LIGHT for row in ("[data-i]", ".sd-ref")],
    # The Warp timeline's memory waits: --kt-vmem is --warn, a brown ink that drew khaki bands at the bands' 55 %
    # fill. Inside the drawing (the SVG bands and the canvas, which reads --kt-* from its own computed style) light
    # paints them a clean amber; --kt-vmem as text outside the drawing keeps the AA ink.
    (".kt-canvas", "--kt-vmem: #d99a00;"),
    # the welcome and what's-new scrims follow the soft light shadow colour (--c000000), as the others do
    ("dialog.ks-wn::backdrop, dialog.ks-wc:not(.ks-wc-pointing)::backdrop",
     "background: color-mix(in srgb, var(--c000000) 45%, transparent);"),
    # small text that read under 4.5:1 only on light: dimmed by opacity, or ink on its own tint
    (".sc-head .sc-ghost, #sassArch > .sa-when", "opacity: 1;"),
    # the palette is a white card over the slate scrim; its keyboard row is a 15 % accent tint, where its small grey
    # text keeps 4.5:1, with a 3 px accent bar on its left edge for the cursor
    (".cmdk-box", "background: var(--bg);"),
    (".cmdk-row.act",
     "background: color-mix(in srgb, var(--accent) 15%, var(--bg)); box-shadow: inset 3px 0 0 var(--accent);"),
    # a settings section's count on its accent tint, and the guest header's "Sign in" on the frame: a deep indigo
    # (the accent 60 % of the way to the text colour, about 7:1), where the plain accent read 4.0 and 4.4:1
    (".kss-nav button .n", "color: color-mix(in srgb, var(--accent) 60%, var(--fg));"),
    ("#ksVisitor .hdr-visitor-act:not(.hdr-visitor-reg)", "color: color-mix(in srgb, var(--accent) 60%, var(--fg));"),
    # a live-register chip read or written at the current row sits on a 14 % tint, where the predicate and uniform
    # predicate inks fell to 3.7:1 (`±P0`): there those two inks move a fifth of the way to the text colour
    (".lvchip.lv-rd, .lvchip.lv-rw",
     f"--cec8e2c: color-mix(in srgb, {HAND_LIGHT['ec8e2c']} 78%, var(--fg)); "
     f"--cf0b429: color-mix(in srgb, {HAND_LIGHT['f0b429']} 78%, var(--fg));"),
]

# Rows a lit source line reaches (`.row.ll-hi`). Dark's slate wash was 1.2:1 in light, so light
# paints an accent tint (>= 1.5:1 on --bg) and mixes each mid ink inside the row toward --fg
# until it reads LIT_ROW_INK_AA, via `--lit-<token>` shadows so user colours still drive it.
# Guards: tests/test_theme_contrast.py and test_theme_contrast_ui.py.
LIT_ROW_SELECTOR = ".row.ll-hi"
LIT_ROW_TINT = 27         # % of --accent over --bg: a lavender row, 1.53:1 on the default light page
LIT_ROW_INK_AA = 4.6      # the darkened inks' floor on the tint, a hair over AA


def _norm(hexs: str) -> str:
    """Lowercase; expand #abc/#abcd to 6/8 digits (no leading #)."""
    h = hexs.lstrip("#").lower()
    if len(h) in (3, 4):
        h = "".join(c * 2 for c in h)
    return h


def _srgb_to_oklab(r: float, g: float, b: float):
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = lin(r), lin(g), lin(b)
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = l ** (1 / 3), m ** (1 / 3), s ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _oklab_to_srgb(L: float, a: float, b: float):
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    def unlin(c):
        c = max(0.0, min(1.0, c))
        return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return unlin(r), unlin(g), unlin(bb)


def _oklab_of(hex6: str):
    return _srgb_to_oklab(*(int(hex6[i:i + 2], 16) / 255 for i in (0, 2, 4)))


def _hex_of_oklab(L: float, a: float, b: float) -> str:
    r, g, bb = _oklab_to_srgb(L, a, b)
    return "#%02x%02x%02x" % (round(r * 255), round(g * 255), round(bb * 255))


def _flip_light(hex6: str) -> str:
    """Auto light value of a text or fill colour: flip OKLab lightness, keep hue, damp chroma."""
    L, a, bb = _oklab_of(hex6)
    nL = max(0.0, min(1.0, 1.02 - 0.88 * L))
    ca = 0.72
    return _hex_of_oklab(nL, a * ca, bb * ca)


# How the CSS uses a base colour decides its light value when HAND_LIGHT names none (light_value). The plain flip
# above turned every dark surface (OKLab L ~0.2) into a mid grey (L ~0.84) and every dark line into a heavy grey, so
# the light page was the dark page's slabs and rails inverted. Now a dark colour used only behind things becomes a
# near-white wash of its hue, a mid colour used only behind things keeps its hue as a fill, a dark colour used for
# lines becomes a light crisp border, and the rest take the flip. A flipped page ink then darkens until it reads
# LIGHT_INK_AA on the inset background; a near-black ink is text on a fill and flips with it.
SURFACE_MAX_L = 0.42      # a background-only colour darker than this is a surface
LINE_MAX_L = 0.62         # a line-only colour darker than this is a rule or a border
LIGHT_INK_AA = 4.6        # a flipped ink's floor against SEMANTIC_LIGHT["bg2"]
DECL_RE = re.compile(r"([\w-]+)\s*:\s*([^;{}]*)")


def css_roles() -> dict:
    """{base hex: set of roles}: how the webui CSS uses each --c<hex>, its alpha tints counted for their base.
    A role is "surface" (a background), "line" (a border, outline, rule, stroke or scrollbar thumb), "shadow" or
    "ink" (anything else, a custom property included, so a colour of unknown use keeps the flip)."""
    roles = {}
    for f in css_files():
        css = COMMENT_RE.sub("", (WEBUI / f).read_text())
        for prop, val in DECL_RE.findall(css):
            if prop.startswith("background"):
                role = "surface"
            elif prop.startswith(("border", "outline", "column-rule")) or prop in ("stroke", "scrollbar-color"):
                role = "line"
            elif prop in ("box-shadow", "text-shadow"):
                role = "shadow"
            else:
                role = "ink"
            for h in VARREF_RE.findall(val):
                roles.setdefault(h[:6], set()).add(role)
    return roles


def light_value(base: str, roles: set) -> str:
    """The light theme's value of a base colour that no semantic token aliases."""
    if base in HAND_LIGHT:
        return HAND_LIGHT[base]
    L, a, b = _oklab_of(base)
    if roles and roles <= {"surface", "shadow"}:
        if L < SURFACE_MAX_L:
            # a wash: 0.985 for the page-dark surfaces down to 0.90 for raised ones, half the hue's chroma
            return _hex_of_oklab(max(0.90, min(0.985, 0.985 - 0.3 * (L - 0.12))), a * 0.5, b * 0.5)
        # a fill (a bar, a swatch, a marker): its own hue and chroma, no lighter than reads on white
        return _hex_of_oklab(min(L, 0.72), a, b)
    if roles and "line" in roles and roles <= {"line", "surface", "shadow"} and L < LINE_MAX_L:
        # a border: 0.91 for the faintest rules down to 0.76 for the strongest, half the hue's chroma
        return _hex_of_oklab(max(0.76, min(0.91, 0.93 - 0.4 * (L - 0.2))), a * 0.5, b * 0.5)
    ink = _flip_light(base)
    if L < 0.3:
        return ink          # a near-black ink is the text on a bright fill (a pill, a chip), and the fill flips too
    inset = _rgb(SEMANTIC_LIGHT["bg2"])
    nL, na, nb = _oklab_of(ink.lstrip("#"))
    while _contrast(_rgb(ink), inset) < LIGHT_INK_AA and nL > 0.05:
        nL -= 0.01
        ink = _hex_of_oklab(nL, na, nb)
    return ink


def _is_grey(a: float, b: float, ref_grey: str) -> bool:
    """Whether an OKLab (a, b) is a grey of the reference theme whose grey is `ref_grey` (see NEUTRAL_MAX_C)."""
    chroma = math.hypot(a, b)
    if chroma < NEUTRAL_MAX_C:
        return True
    _, ga, gb = _oklab_of(ref_grey.lstrip("#"))
    gap = abs(math.degrees(math.atan2(b, a) - math.atan2(gb, ga))) % 360
    return chroma < GREY_MAX_C and min(gap, 360 - gap) <= GREY_HUE_SPAN


def derived_value(base: str, roles: set, theme: str, light: str) -> str:
    """An extra theme's value of a base colour that no semantic token aliases, from its tone's reference value (dark's
    own hex, or `light`, the light theme's value). The reference page's lightness moves to the theme's page, with the
    far end fixed (white on a dark page, black on a light one); a grey (_is_grey) takes the theme's grey hue, fading
    toward that far end; dark's accent blues take the theme's accent hue; and an ink keeps the contrast it had on the
    reference inset background, up to LIGHT_INK_AA, on the theme's own."""
    t = EXTRA_THEMES[theme]
    tokens = t["tokens"]
    dark_page = t["tone"] == "dark"
    ref_tokens = SEMANTIC_DARK if dark_page else SEMANTIC_LIGHT
    ref = ("#" + base) if dark_page else light
    far = 1.0 if dark_page else 0.0
    L, a, b = _oklab_of(ref.lstrip("#"))
    ref_page, page = _oklab_of(ref_tokens["bg"].lstrip("#"))[0], _oklab_of(tokens["bg"].lstrip("#"))[0]
    nL = far + (L - far) * (page - far) / (ref_page - far)
    chroma = math.hypot(a, b)
    if base in ACCENT_FAMILY:
        _, aa, ab = _oklab_of(tokens["accent"].lstrip("#"))
        hue = math.atan2(ab, aa)
        a, b = chroma * math.cos(hue), chroma * math.sin(hue)
    elif _is_grey(a, b, ref_tokens["muted"]):
        hue, grey = math.radians(t["grey"][0]), t["grey"][1] * min(1.0, abs(far - nL) / 0.5)
        a, b = grey * math.cos(hue), grey * math.sin(hue)
    out = _hex_of_oklab(nL, a, b)
    if "ink" not in roles:
        return out
    inset, ref_inset = _rgb(tokens["bg2"]), _rgb(ref_tokens["bg2"])
    floor = min(LIGHT_INK_AA, _contrast(_rgb(ref), ref_inset))
    step = 0.01 if dark_page else -0.01
    while _contrast(_rgb(out), inset) < floor and 0.0 < nL < 1.0:
        nL += step
        out = _hex_of_oklab(nL, a, b)
    return out


def _rgb(hex6: str):
    return tuple(int(hex6.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))


def _contrast(c1, c2) -> float:
    """WCAG contrast ratio of two (r, g, b) 0..255 colours."""
    def lum(c):
        f = [v / 255 / 12.92 if v / 255 <= 0.03928 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]
    a, b = lum(c1), lum(c2)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _mix(c1, c2, pct: int):
    """color-mix(in srgb, c1 pct%, c2): gamma-encoded channels, as CSS does."""
    return tuple(c1[i] * pct / 100 + c2[i] * (1 - pct / 100) for i in range(3))


def lit_row_inks(light_vals: dict, tokens: dict = SEMANTIC_LIGHT):
    """(tint, {var: pct}) for a light-tone theme's lit rows: a var readable on --bg (>= 4.5:1) but
    not on the tint is darkened by the largest mix toward --fg that keeps it."""
    bg, fg = _rgb(tokens["bg"]), _rgb(tokens["fg"])
    tint = _mix(_rgb(tokens["accent"]), bg, LIT_ROW_TINT)
    out = {}
    for name, hexv in light_vals.items():
        c = _rgb(hexv)
        if _contrast(c, bg) < 4.5 or _contrast(c, tint) >= LIT_ROW_INK_AA:
            continue
        pct = next(p for p in range(99, -1, -1) if _contrast(_mix(c, fg, p), tint) >= LIT_ROW_INK_AA)
        out[name] = pct
    return tint, out


def _root_aliases():
    """[(name, token)] of every `--name: var(--token)` in a bare `:root { }` of the CSS, in order."""
    out = []
    seen = set()
    for f in css_files():
        css = COMMENT_RE.sub("", (WEBUI / f).read_text())
        for m in re.finditer(r"^:root\s*\{([^{}]*)\}", css, re.M):
            for pair in re.findall(r"--([\w-]+)\s*:\s*var\(--([\w-]+)\)\s*;", m.group(1)):
                if pair not in seen:
                    seen.add(pair)
                    out.append(pair)
    return out


HC_LINE_MIN_L = 0.62      # a high-contrast border or rule is at least this light: >= 3:1 on the black page


def _hc_dark(hex6: str, roles: set = frozenset()) -> str:
    """The high-contrast value of a base colour, pushed from dark's: a colour used only for lines (a border, a rule, a
    divider) becomes a light grey that reads on black, any other dark colour (a surface) darker, a light one lighter.
    A mid or light colour used only behind things (a fill, a chip) keeps dark's value: the ink on it moves away from it
    (a light ink lighter, a dark one darker), so the pair reads at least as well as in dark. Lightened with its ink,
    the "stall (exact)" chip's slate read 4.31:1 under its white text."""
    r = int(hex6[0:2], 16) / 255
    g = int(hex6[2:4], 16) / 255
    b = int(hex6[4:6], 16) / 255
    L, a, bb = _srgb_to_oklab(r, g, b)
    if roles and "line" in roles and roles <= {"line", "shadow"}:
        nL = max(L, HC_LINE_MIN_L)
    elif L < 0.45:
        nL = L * 0.72
    elif roles and roles <= {"surface", "shadow"}:
        return "#" + hex6
    else:
        nL = min(1.0, L * 1.12 + 0.03)
    r, g, b = _oklab_to_srgb(nL, a, bb)
    return "#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255))


HEX_RE = re.compile(r"#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3,4}\b")
COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)


# chrome font sizes up to CHROME_MAX_PX scale with --chrome-scale; body and code have own tokens
CHROME_MAX_PX = 12.5
FONT_SIZE_RE = re.compile(r"font-size:\s*(\d+(?:\.\d+)?)px\b")


def _sub_sizes(chunk: str) -> str:
    def rep(m):
        n = float(m.group(1))
        if n > CHROME_MAX_PX:
            return m.group(0)
        return f"font-size: {floored(m.group(1))}"
    return FONT_SIZE_RE.sub(rep, chunk)


# The chrome text floor (docs/CHROME.md): a scaled size never drops under --chrome-floor (10 px)
# nor rises above its design size; only scales under 100 % are affected.
def floored(px: str) -> str:
    # fallbacks keep a page without theme.css at the design size
    return (f"max(min({px}px, var(--chrome-floor, 10px)), "
            f"calc({px}px * var(--chrome-scale, 1)))")


# a bare scaled chrome size; one already inside max(min(...)) is left (idempotent)
BARE_SCALED_RE = re.compile(
    r"(?<!var\(--chrome-floor, 10px\)\), )calc\((\d+(?:\.\d+)?)px \* var\(--chrome-scale(?:, 1)?\)\)")
FONT_DECL_RE = re.compile(r"(\bfont(?:-size)?\s*:[^;{}]*)")


def floor_chrome_sizes(text: str) -> str:
    def decl(m):
        return BARE_SCALED_RE.sub(lambda k: floored(k.group(1)), m.group(1))
    out, pos = [], 0
    for m in COMMENT_RE.finditer(text):
        out.append(FONT_DECL_RE.sub(decl, text[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(FONT_DECL_RE.sub(decl, text[pos:]))
    return "".join(out)


def rewrite_css(text: str, found: set) -> str:
    """Hex literals -> var(--c<hex>), chrome font sizes -> calc(Npx * var(--chrome-scale)),
    outside comments."""
    out = []
    pos = 0
    for m in COMMENT_RE.finditer(text):
        out.append(_sub_sizes(_sub_hex(text[pos:m.start()], found)))
        out.append(m.group(0))          # comments verbatim
        pos = m.end()
    out.append(_sub_sizes(_sub_hex(text[pos:], found)))
    return "".join(out)


def _sub_hex(chunk: str, found: set) -> str:
    def rep(m):
        h = _norm(m.group(0))
        found.add(h)
        return f"var(--c{h})"
    return HEX_RE.sub(rep, chunk)


def lit_row_block(L: list, name: str, tokens: dict, values: dict, bases: list, sem_of) -> None:
    """A light-tone theme's lit line rows (LIT_ROW_*): the tint at :root, then the row's darkened inks. `values` are
    the theme's own values of the bases no token aliases."""
    vals = {t: v for t, v in tokens.items() if re.fullmatch(r"#[0-9a-fA-F]{6}", v)}
    lit_bases = {}
    for b in bases:
        tok = sem_of(b)
        if tok:
            lit_bases[b] = tok
        else:
            vals["c" + b] = values[b]
    _, inks = lit_row_inks(vals, tokens)
    sem_inks = [t for t in tokens if t in inks]
    L.append(f':root[data-theme="{name}"] {{')
    L.append(f"  --lit-row: color-mix(in srgb, var(--accent) {LIT_ROW_TINT}%, var(--bg));")
    for t in sem_inks:
        L.append(f"  --lit-{t}: color-mix(in srgb, var(--{t}) {inks[t]}%, var(--fg));")
    L.append("}")
    L.append(f':root[data-theme="{name}"] {LIT_ROW_SELECTOR} {{')
    L.append("  background: var(--lit-row) !important;")
    for t in sem_inks:
        L.append(f"  --{t}: var(--lit-{t});")
    for b in bases:
        if lit_bases.get(b) in sem_inks:      # an alias: re-resolve it on the row
            L.append(f"  --c{b}: var(--{lit_bases[b]});")
        elif "c" + b in inks:
            L.append(f"  --c{b}: color-mix(in srgb, {vals['c' + b]} {inks['c' + b]}%, var(--fg));")
    # a hand :root alias of a darkened ink (the ktime palette) must be re-resolved on the row too
    for alias, tok in _root_aliases():
        if tok in sem_inks:
            L.append(f"  --{alias}: var(--{tok});")
    L.append("}")


def build_theme_css(found: set) -> str:
    sem_by_dark = {}
    for tok, val in SEMANTIC_DARK.items():
        if val.startswith("#"):
            sem_by_dark.setdefault(_norm(val), tok)
    sem_by_dark.update(LEGACY_ALIASES)

    bases = sorted({h[:6] if len(h) == 8 else h for h in found})
    alphas = sorted(h for h in found if len(h) == 8)

    def sem_of(base):
        return sem_by_dark.get(base)

    roles = css_roles()
    light_of = {b: light_value(b, roles.get(b, set())) for b in bases if not sem_of(b)}

    L = []
    L.append("/* GENERATED by scripts/gen_theme.py — DO NOT HAND-EDIT.")
    L.append("   Edit the maps in the script and re-run. Layers:")
    L.append("   1. semantic tokens per theme (the settings dialog edits these),")
    L.append("   2. --c<hex> base colors (alias to a token, or per-theme literal),")
    L.append("   3. alpha tints as color-mix of the base. */")

    def sem_block(sel, table):
        L.append(sel + " {")
        for tok, val in table.items():
            L.append(f"  --{tok}: {val};")
        L.append("}")

    sem_block(":root", SEMANTIC_DARK)
    L.append(':root { color-scheme: dark; }')
    sem_block(':root[data-theme="light"]', SEMANTIC_LIGHT)
    L.append(':root[data-theme="light"] { color-scheme: light; }')
    sem_block(':root[data-theme="hc"]', SEMANTIC_HC)
    L.append(':root[data-theme="hc"] { color-scheme: dark; }')
    for name, t in EXTRA_THEMES.items():
        sem_block(f':root[data-theme="{name}"]', t["tokens"])
        L.append(f':root[data-theme="{name}"] {{ color-scheme: {t["tone"]}; }}')
        if "selection" in t["tokens"]:
            L.append(f':where(:root[data-theme="{name}"]) ::selection {{ background: var(--selection); color: var(--fg); }}')

    L.append(":root {")
    for b in bases:
        tok = sem_of(b)
        L.append(f"  --c{b}: var(--{tok});" if tok else f"  --c{b}: #{b};")
    L.append("}")
    L.append(':root[data-theme="light"] {')
    for b in bases:
        if not sem_of(b):
            L.append(f"  --c{b}: {light_of[b]};")
    L.append("}")
    L.append(':root[data-theme="hc"] {')
    for b in bases:
        if sem_of(b):
            continue
        L.append(f"  --c{b}: {_hc_dark(b, roles.get(b, set()))};")
    L.append("}")
    extra_of = {name: {b: derived_value(b, roles.get(b, set()), name, light_of[b]) for b in light_of}
                for name in EXTRA_THEMES}
    for name in EXTRA_THEMES:
        L.append(f':root[data-theme="{name}"] {{')
        for b in bases:
            if not sem_of(b):
                L.append(f"  --c{b}: {extra_of[name][b]};")
        L.append("}")

    # alpha tints follow their base variable in every theme
    L.append(":root {")
    for h in alphas:
        base, aa = h[:6], h[6:8]
        pct = round(int(aa, 16) / 255 * 100)
        L.append(f"  --c{h}: color-mix(in srgb, var(--c{base}) {pct}%, transparent);")
    L.append("}")

    L.append("/* light-only rules: see LIGHT_RULES in the producer; every light-tone theme takes them */")
    edges = {"light": LIGHT_PANE_EDGE, **{n: t["edge"] for n, t in EXTRA_THEMES.items() if t["tone"] == "light"}}
    for name in LIGHT_TONE:
        L.append(f':root[data-theme="{name}"] {{ --pane-edge: {edges[name]}; }}')
    for sel, decl in LIGHT_RULES:
        L.append(",\n".join(f':root[data-theme="{name}"] ' + x.strip() for name in LIGHT_TONE for x in sel.split(","))
                 + " { " + decl + " }")

    L.append("/* lit line rows: see LIT_ROW_* in the producer */")
    for name in LIGHT_TONE:
        tokens = SEMANTIC_LIGHT if name == "light" else EXTRA_THEMES[name]["tokens"]
        values = light_of if name == "light" else extra_of[name]
        lit_row_block(L, name, tokens, values, bases, sem_of)

    L.append(":root {")
    L.append(f"  --theme-default: {DEFAULT_THEME};  /* gen_theme.py DEFAULT_THEME */")
    L.append("  --ui-font-size: 13px;")
    L.append("  --code-font-size: 13px;")
    L.append("  --chrome-scale: 1;     /* pane headers, pills, chips, hints */")
    L.append("  --chrome-floor: 10px;  /* the smallest a scaled chrome size may get (floored) */")
    L.append("  /* FORM CONTROLS are read AND clicked, so they follow the BASE font size,")
    L.append("     never the chrome tier: a chip-sized label must not shrink the dropdown")
    L.append("     inside it.  One token decides the size of every select/input/textarea")
    L.append("     face on the page — see style.css \"controls never shrink\".  Two px")
    L.append("     above the body text: a native dropdown's popup (macOS draws it) takes")
    L.append("     the face's size, and at the body size it read \"very small\" (owner")
    L.append("     2026-09-30).  --ui-scale scales the step with the UI.")
    L.append("     The step is capped near the CHROME text (12 px * chrome scale + 2 px):")
    L.append("     a roomy base font drew selects at 16 px beside 11 px labels (UX audit 2,")
    L.append("     2026-10-03).  Never under the body size, so a control still never")
    L.append("     shrinks below the text around it. */")
    L.append("  --control-font-size: max(var(--ui-font-size),")
    L.append("    min(calc(var(--ui-font-size) + 2px * var(--ui-scale, 1)),")
    L.append("        calc(12px * var(--chrome-scale) + 2px * var(--ui-scale, 1))));")
    L.append("  --line-height: 1.5;")
    L.append("  --density: 1;          /* padding multiplier: 0.7 compact .. 1.3 roomy */")
    L.append("  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;")
    L.append("}")
    return "\n".join(L) + "\n"


def build_tokens_js() -> str:
    """theme_tokens.js: the editable tokens and per-theme defaults for the settings dialog."""
    import json
    order = [t for t, v in SEMANTIC_DARK.items() if v.startswith("#")]
    doc = {
        "defaultTheme": DEFAULT_THEME,
        "order": order,
        "desc": {t: TOKEN_DESC.get(t, t) for t in order},
        "dark": {t: SEMANTIC_DARK[t] for t in order},
        "light": {t: SEMANTIC_LIGHT[t] for t in order},
        "hc": {t: SEMANTIC_HC[t] for t in order},
        **{name: {t: th["tokens"][t] for t in order} for name, th in EXTRA_THEMES.items()},
        # each theme's tone, what a consumer with only a dark and a light look draws (settings.js effectiveTone)
        "tone": TONE,
    }
    return ("// GENERATED by scripts/gen_theme.py — DO NOT HAND-EDIT.\n"
            "window.KS_THEME_TOKENS = " + json.dumps(doc, indent=1) + ";\n")


def main():
    found = set()
    for name in css_files():
        p = WEBUI / name
        text = p.read_text()
        new = rewrite_css(text, found)
        found.update(VARREF_RE.findall(new))
        if new != text:
            p.write_text(new)
            print(f"rewrote {name}")
    # the chrome floor reaches every stylesheet and the CSS modules inject from JS strings
    for p in sorted(list(WEBUI.glob("*.css")) + list(WEBUI.glob("*.js"))):
        if p.name in ("theme.css", "theme_tokens.js"):
            continue
        text = p.read_text()
        new = floor_chrome_sizes(text)
        if new != text:
            p.write_text(new)
            print(f"floored {p.name}")
    if not found:
        sys.exit("no colors found — refusing to write an empty theme.css")
    # each output is written only when its bytes changed: a rewrite of the same bytes empties the file for a moment,
    # and a test that read theme.css then could find it empty. Bytes, not decoded text, so that an output cut off
    # inside a character, or saved with other line endings, is rewritten too.
    for name, text in (("theme.css", build_theme_css(found)), ("theme_tokens.js", build_tokens_js())):
        p = WEBUI / name
        data = text.encode("utf-8")
        if not p.exists() or p.read_bytes() != data:
            p.write_bytes(data)
    print(f"theme.css: {len(found)} colors "
          f"({sum(1 for h in found if len(h) == 8)} alpha tints)")


if __name__ == "__main__":
    sys.exit(main())
