"""Captcha pictures for test doors: no drawing, and the loose cable is always at CABLE."""
from types import SimpleNamespace

CABLE = {"x": 300, "y": 400}
PORT = {"x": 300, "y": 360}


class Racks:
    """door_challenge.Racks with a picture always ready."""

    def take(self, leave=0):
        return SimpleNamespace(png=b"a picture", loose=SimpleNamespace(on_cable=lambda x, y: {"x": x, "y": y} == CABLE))
