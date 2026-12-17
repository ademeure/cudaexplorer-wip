"""Models behind the opdump_v1 fixtures. make_fixtures.py compiles this file
under the fixed name ``opdump_v1/models.py``, so the dumps record that
name and no checkout path. Editing a line here moves the recorded source
lines: regenerate the fixtures and the goldens together."""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(32, 32)

    def forward(self, x):
        return x + torch.relu(self.fc(x))


class MLPFwBw(nn.Module):
    """SmallMLP-style: two identical blocks (unique groups), a getitem
    split and a bf16 slice."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.fc2 = nn.Linear(32, 16)
        self.ln = nn.LayerNorm(16)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        for blk in self.blocks:
            h = blk(h)
        a, c = h.split(16, dim=-1)
        lo = (a.to(torch.bfloat16) * 2).float()
        h = torch.cat([lo, c], dim=-1)
        return self.ln(self.fc2(h))


class FP8Mix(nn.Module):
    """Forward-only: e4m3fn, e5m2 and e8m0fnu intermediates, bf16 values
    in f16's normal range, an f16 tensor and a 0-dim scalar."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 16)

    def forward(self, x):
        h = self.fc(x)
        q4 = h.to(torch.float8_e4m3fn)
        q5 = h.to(torch.float8_e5m2)
        e8 = (h.abs() + 0.25).to(torch.float8_e8m0fnu)
        hb = (h.abs() + 1.0).to(torch.bfloat16)
        hh = h.to(torch.float16)
        y = q4.float() + q5.float() + e8.float() + hb.float() + hh.float()
        s = y.sum()
        return y * s


class Lossy(nn.Module):
    """Forward-only: f32 and subnormal-range bf16 intermediates, for the
    ``aggressive`` and ``f32round`` storage modes."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        h = self.fc(x)
        tiny = (h * 1e-6).to(torch.bfloat16)
        return h + tiny.float()


class OptTiny(nn.Module):
    """For the optimizer-section fixture: one AdamW step on a tiny Linear."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def forward(self, x):
        return self.fc(x)


class Literals(nn.Module):
    """Forward-only: the argument literals a replay script must carry
    exactly: -inf, inf, nan, -0.0, -1e30, an int list from a tuple, a
    stepped slice, dtype, device, memory_format and bool flags."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        h = self.fc(x)
        m = h.masked_fill(h < -0.5, float("-inf"))
        s = torch.softmax(m, dim=-1)
        n = torch.where(h > 1.0, torch.full_like(h, float("nan")), h)
        c = torch.nan_to_num(n, nan=0.0, posinf=float("inf"), neginf=-1e30)
        k = c.clamp(min=-0.0, max=float("inf"))
        a = k.amax(dim=(0, 1), keepdim=True)
        sl = h[:, 1:7:2]
        z = torch.zeros(2, 3, dtype=torch.int64, device=x.device)
        cl = h.reshape(2, 2, 2, 2).contiguous(memory_format=torch.channels_last)
        i = torch.argmax(h, dim=-1)
        return s + a, sl * 2, z.sum() + i.sum(), cl.float(), k
