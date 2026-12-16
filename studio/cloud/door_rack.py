"""A made-up server rack, seen from behind, with one cable unplugged. The door draws a new one for each captcha
(door_challenge.py).

The rack is a small 3D scene in rack units (x right, y down, z towards the viewer, the rack's back at z = 0). Four
compute trays sit above the switch trays and four below. Each of a tray's four cables leaves its socket, runs along a
lane of its own and plugs into a switch, so the cables of one column nest like brackets and never cross. Then one end
of one cable comes out and hangs below its empty port.

numpy paints it straight into pixels, because no studio has an SVG rasteriser. The PNG holds nothing but the pixels."""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass

import numpy as np

WIDTH, HEIGHT = 720, 960
COLUMNS = 4                  # cables of one compute tray
TRAYS = 4                    # compute trays above the switches, and below them, and the switch trays between
RACK_WIDTH, RACK_DEPTH = 11.6, 5.6
FIRST_COLUMN, COLUMN_PITCH = 1.85, 2.63
LANE_START, LANE_PITCH = .54, .17
SWITCH_SOCKET = .22          # how far left or right of its column's middle a switch socket sits
CABLE, PLUG = .076, (.33, .33)
# Every end that can hang loose, as (column, above the switches, lane, end). End 0 is at the tray and 1 at the switch.
LOOSE_ENDS = [(column, above, lane, end) for column in range(COLUMNS) for above in (True, False)
              for lane in range(TRAYS) for end in (0, 1)]
HANGING = 17                 # how many points of a cable's path lie between its plug and its lane (see _smooth)
REACH = 48                   # how far from the hanging end a click still counts, in picture pixels
PORT_FRAME = (11, 12)        # how far an empty port reaches from its middle, across and down, in picture pixels

NIGHT = "#0a1223"
CABLES = ("#4fe0ba", "#62bdff", "#ffc84f", "#ff8662", "#b99bff")


def _colour(value) -> np.ndarray:
    if isinstance(value, str):
        value = [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return np.asarray(value, np.float32)


def _mix(a, b, part: float) -> np.ndarray:
    return _colour(a) * (1 - part) + _colour(b) * part


class Canvas:
    """Soft-edged polygons and round lines on an array of pixels. Each shape works out every nearby pixel's distance
    to it, so its edges are smooth without drawing at a larger size first."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.rgb = np.zeros((height, width, 3), np.float32)

    def _window(self, points, pad):
        """The rows and columns within ``pad`` of the points, and the middle of each of their pixels."""
        low = np.floor(points.min(0) - pad).astype(int).clip(0, (self.width, self.height))
        high = np.ceil(points.max(0) + pad).astype(int).clip(low, (self.width, self.height))
        x = np.arange(low[0], high[0], dtype=np.float32) + .5
        y = np.arange(low[1], high[1], dtype=np.float32)[:, None] + .5
        return slice(low[1], high[1]), slice(low[0], high[0]), x, y

    def _paint(self, rows, columns, cover, colour):
        region = self.rgb[rows, columns]
        region += cover[..., None] * (colour - region)

    def polygon(self, points, top, bottom=None, *, corner=0.0, soft=1.0, opacity=1.0):
        """A convex polygon, shaded from ``top`` to ``bottom``, with its corners rounded by ``corner`` pixels."""
        p = np.asarray(points, np.float32)
        ahead = np.roll(p, -1, axis=0)
        if np.sum(p[:, 0] * ahead[:, 1] - ahead[:, 0] * p[:, 1]) < 0:
            p = p[::-1]
        if corner:
            edge = np.roll(p, -1, axis=0) - p
            inward = np.stack([-edge[:, 1], edge[:, 0]], 1) / np.hypot(*edge.T)[:, None]
            before = np.roll(inward, 1, axis=0)
            p = p + corner * (inward + before) / (1 + np.sum(inward * before, 1))[:, None]
        rows, columns, x, y = self._window(p, corner + soft)
        near, inside = np.float32(1e9), True
        for (ax, ay), (bx, by) in zip(p, np.roll(p, -1, axis=0)):
            dx, dy, px, py = bx - ax, by - ay, x - ax, y - ay
            along = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1)
            near = np.minimum(near, np.hypot(px - along * dx, py - along * dy))
            inside = inside & (dx * py - dy * px >= 0)
        cover = np.clip(.5 - (np.where(inside, -near, near) - corner) / soft, 0, 1) * opacity
        colour = _colour(top)
        if bottom is not None and y.size:
            colour = colour + (np.linspace(0, 1, len(y), dtype=np.float32)[:, None, None]
                               * (_colour(bottom) - colour))
        self._paint(rows, columns, cover, colour)

    def line(self, path, radius, colour, *, round_=False, soft=1.0, opacity=1.0):
        """A line of a given thickness. A ``round_`` one is lit from the upper left, like a tube."""
        path = np.asarray(path, np.float32)
        rows, columns, x, y = self._window(path, radius + soft)
        near = np.full((len(y), len(x)), 1e9, np.float32)
        off_x, off_y = np.zeros_like(near), np.zeros_like(near)
        for a, b in zip(path, path[1:]):
            r, c, px, py = self._window(np.stack([a, b]), radius + soft)
            part = (slice(r.start - rows.start, r.stop - rows.start),
                    slice(c.start - columns.start, c.stop - columns.start))
            dx, dy = b - a
            px, py = px - a[0], py - a[1]
            along = np.clip((px * dx + py * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
            ox, oy = px - along * dx, py - along * dy
            distance = np.hypot(ox, oy)
            closer = distance < near[part]
            near[part] = np.where(closer, distance, near[part])
            off_x[part] = np.where(closer, ox, off_x[part])
            off_y[part] = np.where(closer, oy, off_y[part])
        colour = _colour(colour)
        if round_:
            nx, ny = off_x / radius, off_y / radius
            lit = np.maximum(-.42 * nx - .55 * ny + .72 * np.sqrt(np.maximum(1 - nx * nx - ny * ny, 0)), 0)[..., None]
            colour = np.minimum(colour * (.38 + .72 * lit) + .5 * lit ** 14, 1)
        self._paint(rows, columns, np.clip((radius - near) / soft + .5, 0, 1) * opacity, colour)

    def png(self) -> bytes:
        pixels = (self.rgb.clip(0, 1) * 255 + .5).astype(np.uint8).reshape(self.height, -1)
        rows = np.full((self.height, 1 + pixels.shape[1]), 2, np.uint8)      # 2: each row is stored as the change
        rows[:, 1:] = np.diff(pixels, axis=0, prepend=np.zeros_like(pixels[:1]))     # from the row above it
        header = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + b"".join(
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
            for kind, data in ((b"IHDR", header), (b"IDAT", zlib.compress(rows.tobytes(), 6)), (b"IEND", b"")))


class View:
    """Where the camera stands. It looks at the rack's back from a little above and from one side."""

    def __init__(self, yaw: float, pitch: float, rack_height: float):
        self.yaw, self.pitch = yaw, pitch
        self.middle = np.array([RACK_WIDTH / 2, rack_height / 2, -RACK_DEPTH / 2])
        self.scale, self.shift = 1.0, np.zeros(2)
        corners = self([(x, y, z) for x in (0, RACK_WIDTH) for y in (0, rack_height) for z in (-RACK_DEPTH, .9)])
        low, high = corners.min(0), corners.max(0)
        room = np.array([WIDTH, HEIGHT]) * (.93, .95)
        self.scale = float((room / (high - low)).min())
        self.shift = np.array([WIDTH, HEIGHT]) / 2 - self.scale * (low + high) / 2

    def __call__(self, points) -> np.ndarray:
        x, y, z = (np.asarray(points, float) - self.middle).T
        x, z = x * math.cos(self.yaw) + z * math.sin(self.yaw), z * math.cos(self.yaw) - x * math.sin(self.yaw)
        y, z = y * math.cos(self.pitch) + z * math.sin(self.pitch), z * math.cos(self.pitch) - y * math.sin(self.pitch)
        nearer = 52 / (52 - z)
        return np.stack([x * nearer, y * nearer], 1) * self.scale + self.shift

    def panel(self, x0, y0, x1, y1, z=0.0):
        return self([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])


@dataclass
class Cable:
    column: int
    path: np.ndarray         # points in rack units, from the compute tray to the switch
    sockets: tuple           # where its two plugs belong, as (x, y)
    plugs: list              # where they are, as (x, y, z, tilt)


@dataclass(frozen=True)
class LooseEnd:
    """Where the unplugged end is in the picture, in pixels. Only the door knows."""
    port: np.ndarray         # the middle of the empty port
    hanging: np.ndarray      # points along the cable, from its plug to where it joins its lane

    def on_cable(self, x: float, y: float) -> bool:
        """Whether a click is on the hanging end. One on the empty port, or nearer to it than to the cable, is not."""
        distance = np.hypot(*(self.hanging - (x, y)).T).min()
        from_port = np.abs(self.port - (x, y))
        return bool(distance <= REACH and distance < np.hypot(*from_port) and (from_port > PORT_FRAME).any())


@dataclass(frozen=True)
class Rack:
    png: bytes
    loose: LooseEnd


def _rows():
    """Each tray from the top, as (kind, top, bottom)."""
    y = 1.1
    for kind, height in (("compute", 1.1), ("switch", .95), ("compute", 1.1)):
        for _ in range(TRAYS):
            yield kind, y, y + height
            y += height + .1


def _smooth(points, steps=4) -> np.ndarray:
    """A cubic B-spline that starts at the first point, ends at the last and rounds every corner between them."""
    p = np.asarray([points[0]] * 2 + list(points) + [points[-1]] * 2, float)
    t = np.arange(steps)[:, None] / steps
    weights = ((1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3)
    return np.vstack([sum(w * p[i + k] for k, w in enumerate(weights)) / 6 for i in range(len(p) - 3)] + [p[-1:]])


def _cable(rng, rows, yaw, column, above, lane, loose=None) -> Cable:
    """The cable of one place. ``loose`` is the end that hangs below its port, if either does."""
    side = 1 if above else -1                # cables from above run right of the sockets, those from below left
    fan = math.copysign(.14, yaw * side)     # the side-on camera spreads the lanes apart instead of closing them up
    centre = FIRST_COLUMN + column * COLUMN_PITCH
    tray = rows[TRAYS - 1 - lane if above else 2 * TRAYS + lane]
    switch = rows[TRAYS + lane if above else 2 * TRAYS - 1 - lane]
    sockets = ((centre, (tray[1] + tray[2]) / 2), (centre + side * SWITCH_SOCKET, (switch[1] + switch[2]) / 2))
    plugs = [(*socket, .3, 0.0) for socket in sockets]
    if loose is not None:
        x, y = sockets[loose]
        lean = rng.choice((-1, 1))
        plugs[loose] = (x + lean * rng.uniform(.04, .16), y + rng.uniform(.56, .68), .75, lean * rng.uniform(.3, .55))

    run, out = centre + side * (LANE_START + LANE_PITCH * lane), .5 + fan * (lane - (TRAYS - 1) / 2)
    (x0, y0, z0, _), (x1, y1, z1, _) = plugs
    length, down = abs(y1 - y0), 1 if y1 > y0 else -1
    bend = min(.3, length / 3)
    along = [(run + rng.uniform(-.018, .018), y, out)
             for y in np.linspace(y0 + down * bend, y1 - down * bend, max(3, round(length / .3)))]
    path = _smooth([(x0, y0, z0 + .12), (x0 + side * .12, y0, z0 + .3), (run, y0, out), *along,
                    (run, y1, out), (x1 + side * .12, y1, z1 + .3), (x1, y1, z1 + .12)])
    return Cable(column, path, sockets, plugs)


# The badge's letters, each a few strokes in a box one unit wide and 1.4 high.
_LETTERS = {
    "N": [[(0, 1.4), (0, 0), (.9, 1.4), (.9, 0)]],
    "V": [[(0, 0), (.48, 1.4), (.96, 0)]],
    "L": [[(0, 0), (0, 1.4), (.8, 1.4)]],
    "7": [[(0, 0), (.9, 0), (.35, 1.4)]],
    "2": [[(.02, .34), (.2, .06), (.55, 0), (.86, .2), (.8, .62), (0, 1.4), (.92, 1.4)]],
    "-": [[(.1, .85), (.6, .85)]],
    "i": [[(.2, .55), (.2, 1.4)], [(.2, .14), (.2, .16)]],
    "s": [[(.62, .64), (.35, .53), (.08, .7), (.2, .93), (.55, 1.05), (.6, 1.3), (.3, 1.42), (.02, 1.28)]],
    "h": [[(0, 0), (0, 1.4)], [(0, .82), (.3, .55), (.62, .72), (.62, 1.4)]],
}
_ADVANCE = {"L": 1.05, "-": .85, "i": .6, "s": .9}


def _badge(canvas, view, text, x, y, size):
    for letter in text:
        for stroke in _LETTERS[letter]:
            canvas.line(view([(x + size * a, y + size * b, .02) for a, b in stroke]), .035 * view.scale, "#eaf0ff")
        x += size * _ADVANCE.get(letter, 1.3)


def _worried_face(canvas, view, x, y):
    """The rack's little screen. It knows that something is wrong."""
    canvas.polygon(view.panel(x - .56, y - .34, x + .56, y + .34, .03), "#0a1426", "#12233c", corner=7)
    for side in (-1, 1):
        canvas.line(view([(x + side * .2, y - .1, .04), (x + side * .2, y - .02, .04)]), .05 * view.scale, "#ffd76e")
        canvas.line(view([(x + side * .12, y - .23, .04), (x + side * .29, y - .18, .04)]), .025 * view.scale, "#ffd76e")
    mouth = _smooth([(x + dx, y + dy, .04) for dx, dy in ((-.16, .22), (-.08, .12), (0, .2), (.08, .12), (.16, .22))])
    canvas.line(view(mouth), .03 * view.scale, "#ffd76e")


def _dye(colour, tint) -> np.ndarray:
    """The colour pulled part of the way to the tint, a little brighter but with its light and dark kept."""
    colour, tint = _colour(colour), _colour(tint)
    return 1.15 * _mix(colour, tint * colour.mean() / tint.mean(), .4)


def _cabinet(canvas, view, rng, rows, height, tint):
    """The rack itself: its floor shadow, side, top, back frame, trays and lights."""
    def shade(colour):
        return _dye(colour, tint)

    w, d = RACK_WIDTH, RACK_DEPTH
    floor = view([(-.4, height, .9), (w + .4, height, .9), (w + .4, height, -d), (-.4, height, -d)])
    canvas.polygon(floor + (0, 8), "#02050c", soft=46, opacity=.75)
    x = 0 if view.yaw > 0 else w
    canvas.polygon(view([(x, 0, -d), (x, 0, 0), (x, height, 0), (x, height, -d)]), shade("#25314f"), shade("#131b33"))
    for i in range(1, 4):                    # the seams of the side's panels
        y = height * i / 4
        canvas.line(view([(x, y, -d + .25), (x, y, -.25)]), .03 * view.scale, "#0c1326", opacity=.7)
    canvas.polygon(view([(0, 0, -d), (w, 0, -d), (w, 0, 0), (0, 0, 0)]), shade("#3a4a73"), shade("#52659a"))
    canvas.polygon(view.panel(0, 0, w, height), shade("#42527d"), shade("#273354"), corner=3)
    canvas.polygon(view.panel(.38, 1.0, w - .38, height - .3), "#070c19", corner=4)
    canvas.line(view([(.06, .05, 0), (w - .06, .05, 0)]), .03 * view.scale, "#8fa4d8", opacity=.8)
    _badge(canvas, view, "NVL72-ish", .55, .3, .36)
    _worried_face(canvas, view, w - 1.1, .53)
    for kind, top, bottom in rows:
        switch = kind == "switch"
        face = shade("#98a8cf" if switch else "#5a6b94")
        canvas.polygon(view.panel(.46, top, w - .46, bottom, .04), face, _mix(face, NIGHT, .28), corner=4)
        canvas.line(view([(.56, top + .05, .04), (w - .56, top + .05, .04)]), .02 * view.scale, "#ffffff", opacity=.35)
        for i in range(COLUMNS + 1):         # air slots between the columns, under the cables
            x = FIRST_COLUMN + (i - .5) * COLUMN_PITCH
            for dy in (.3, .5, .7):
                y = top + dy * (bottom - top)
                canvas.line(view([(max(x - .28, .7), y, .04), (min(x + .28, w - .7), y, .04)]), .035 * view.scale,
                            _mix(face, NIGHT, .55))
        for i in range(2):
            spot = view([(.68 + .2 * i, top + .16, .05)] * 2)
            colour = rng.choice(("#7dffc8", "#7dffc8", "#ffd76e"))
            canvas.line(spot, .11 * view.scale, colour, soft=9, opacity=.35)
            canvas.line(spot, .045 * view.scale, colour)


def _socket(canvas, view, x, y):
    w, h = PLUG
    canvas.polygon(view.panel(x - w * .62, y - h * .68, x + w * .62, y + h * .68, .05), "#dfe6fb", "#aab6d6", corner=3)
    canvas.polygon(view.panel(x - w * .48, y - h * .5, x + w * .48, y + h * .5, .05), "#03060e", "#0c1428", corner=2)
    for i in range(4):                       # gold contacts, seen only when no plug covers them
        at = x + w * (i - 1.5) * .22
        canvas.line(view([(at, y - h * .2, .05), (at, y + h * .22, .05)]), .017 * view.scale, "#d9a441")


def _plug(canvas, view, x, y, z, tilt, colour):
    def box(grow, at, dy=0.0):
        w, h = PLUG[0] / 2 * grow, PLUG[1] / 2 * grow
        c, s = math.cos(tilt), math.sin(tilt)
        return view([(x + a * c - b * s, y + dy + a * s + b * c, at) for a, b in ((-w, -h), (w, -h), (w, h), (-w, h))])

    canvas.polygon(box(1.1, z) + (4, 7), NIGHT, soft=9, opacity=.5)
    for step in range(5):                    # its depth, from the socket towards the viewer
        canvas.polygon(box(1, z - .22 + .05 * step), "#7f8bad", "#56617f", corner=3)
    canvas.polygon(box(1, z), "#f6f8ff", "#c3cce4", corner=3)
    canvas.polygon(box(.62, z + .01), _mix(colour, "#ffffff", .15), _mix(colour, NIGHT, .25), corner=2)


def _draw_cable(canvas, view, cable, colour):
    for plug in cable.plugs:
        _plug(canvas, view, *plug, colour)
    path = view(cable.path)
    canvas.line(path + (4, 7), CABLE * 1.15 * view.scale, NIGHT, soft=8, opacity=.5)
    canvas.line(path, CABLE * view.scale, colour, round_=True)


def _tie(canvas, view, rows, column, above):
    """The strap round a column's lanes."""
    side = 1 if above else -1
    lanes = FIRST_COLUMN + column * COLUMN_PITCH + side * LANE_START
    x0, x1 = sorted((lanes - side * .12, lanes + side * (LANE_PITCH * (TRAYS - 1) + .12)))
    y = rows[TRAYS if above else 2 * TRAYS][1] - .05
    canvas.polygon(view.panel(x0, y - .1, x1, y + .1, .78), "#39466c", "#1a2340", corner=4)


def draw(rng, loose_end=None) -> Rack:
    """One rack. ``rng`` is a random.Random, and the door's is secrets.SystemRandom. ``loose_end`` is one of
    LOOSE_ENDS, any of them unless it is named."""
    rows = list(_rows())
    height = rows[-1][2] + .45
    *broken, end = loose_end or rng.choice(LOOSE_ENDS)
    yaw = math.radians(rng.uniform(19, 29)) * rng.choice((-1, 1))
    view = View(yaw, math.radians(rng.uniform(12, 18)), height)
    tint = rng.choice(CABLES)
    colours = rng.sample(CABLES, COLUMNS)

    canvas = Canvas(WIDTH, HEIGHT)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    glow = np.exp(-(((x / WIDTH - .5) / .55) ** 2 + ((y / HEIGHT - .42) / .55) ** 2))[..., None]
    canvas.rgb[:] = _colour(NIGHT) + glow * (_dye("#35466f", tint) - _colour(NIGHT))
    _cabinet(canvas, view, rng, rows, height, tint)

    cables = [_cable(rng, rows, yaw, column, above, lane)
              for column in range(COLUMNS) for above in (True, False) for lane in range(TRAYS)
              if [column, above, lane] != broken]
    loose = _cable(rng, rows, yaw, *broken, loose=end)
    for cable in (*cables, loose):
        for socket in cable.sockets:
            _socket(canvas, view, *socket)
    for cable in cables:
        _draw_cable(canvas, view, cable, colours[cable.column])
    for column in range(COLUMNS):
        for above in (True, False):
            _tie(canvas, view, rows, column, above)
    _draw_cable(canvas, view, loose, colours[loose.column])      # last, so that nothing hides it
    path = loose.path if end == 0 else loose.path[::-1]
    return Rack(canvas.png(), LooseEnd(view([(*loose.sockets[end], .05)])[0], view(path[:HANGING])))
