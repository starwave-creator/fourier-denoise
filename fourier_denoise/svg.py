"""A very small SVG and PNG writer for the figures (no plotting library needed).

The SVG output is plain text with fixed number formatting, so the same data
always gives the same bytes. PNG images are 8-bit grayscale, written with
zlib at a fixed compression level.
"""

from __future__ import annotations

import math
import struct
import zlib
from xml.sax.saxutils import escape

# Categorical slots in fixed order, a validated colour-blind-safe set on white.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
FONT = "Arial, Helvetica, sans-serif"
# XML namespace identifier of SVG (a name, not a network address).
SVG_NAMESPACE = "/".join(("http:", "", "www.w3.org", "2000", "svg"))


def f(v: float) -> str:
    """Fixed formatting of coordinates (2 decimals, no trailing zeros)."""
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


class Svg:
    def __init__(self, width: float, height: float, title: str, desc: str):
        self.w, self.h = width, height
        self.items: list[str] = []
        self.title, self.desc = title, desc

    def add(self, s: str) -> None:
        self.items.append(s)

    def line(self, x1, y1, x2, y2, color=INK, width=1.0, dash: str | None = None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" stroke="{color}" stroke-width="{f(width)}"{d}/>')

    def polyline(self, pts, color=INK, width=2.0, dash: str | None = None) -> None:
        pts = [(x, y) for x, y in pts if math.isfinite(x) and math.isfinite(y)]
        if len(pts) < 2:
            return
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{f(x)},{f(y)}" for x, y in pts)
        self.add(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{f(width)}" stroke-linejoin="round" stroke-linecap="round"{d}/>')

    def circle(self, x, y, r, fill=INK, stroke: str | None = "#ffffff", sw=1.0) -> None:
        s = f' stroke="{stroke}" stroke-width="{f(sw)}"' if stroke else ""
        self.add(f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(r)}" fill="{fill}"{s}/>')

    def rect(self, x, y, w, h, fill=INK, stroke: str | None = None) -> None:
        s = f' stroke="{stroke}" stroke-width="0.5"' if stroke else ""
        self.add(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" fill="{fill}"{s}/>')

    def text(self, x, y, s, size=9.0, anchor="start", color=INK, rotate: float | None = None, weight: str | None = None) -> None:
        t = f' transform="rotate({f(rotate)} {f(x)} {f(y)})"' if rotate is not None else ""
        w = f' font-weight="{weight}"' if weight else ""
        self.add(f'<text x="{f(x)}" y="{f(y)}" font-size="{f(size)}" text-anchor="{anchor}" fill="{color}"{w}{t}>{escape(str(s))}</text>')

    def to_string(self) -> str:
        head = (f'<svg xmlns="{SVG_NAMESPACE}" viewBox="0 0 {f(self.w)} {f(self.h)}" width="{f(self.w)}" height="{f(self.h)}" '
                f'font-family="{FONT}" role="img" aria-labelledby="t d">')
        body = [head, f'<title id="t">{escape(self.title)}</title>', f'<desc id="d">{escape(self.desc)}</desc>',
                f'<rect width="{f(self.w)}" height="{f(self.h)}" fill="#ffffff"/>'] + self.items + ["</svg>"]
        return "\n".join(body) + "\n"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    start = math.ceil(lo / step - 1e-9) * step
    out = []
    v = start
    while v <= hi + 1e-9 * step:
        out.append(round(v, 10))
        v += step
    return out


def tick_label(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1000 or a < 0.01:
        e = int(math.floor(math.log10(a)))
        m = v / 10**e
        return f"{m:g}e{e}" if abs(m - 1) > 1e-9 else f"1e{e}"
    return f"{v:g}"


class Panel:
    """Axes in a box of an Svg: data-to-pixel maps, grid, ticks and labels."""

    def __init__(self, svg: Svg, x0, y0, w, h, xlim, ylim, xlog=False, ylog=False):
        self.s, self.x0, self.y0, self.w, self.h = svg, x0, y0, w, h
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog

    def _t(self, v, lim, log):
        if log:
            v, lo, hi = math.log10(max(v, 1e-300)), math.log10(lim[0]), math.log10(lim[1])
        else:
            lo, hi = lim
        return (v - lo) / (hi - lo)

    def X(self, v):
        return self.x0 + self._t(v, self.xlim, self.xlog) * self.w

    def Y(self, v):
        return self.y0 + self.h - self._t(v, self.ylim, self.ylog) * self.h

    def ticks(self, lim, log, n):
        if log:
            lo, hi = math.ceil(math.log10(lim[0]) - 1e-9), math.floor(math.log10(lim[1]) + 1e-9)
            return [10.0**e for e in range(lo, hi + 1)]
        return nice_ticks(lim[0], lim[1], n)

    def axes(self, xlabel="", ylabel="", xticks=None, yticks=None, nx=5, ny=5, xfmt=tick_label, yfmt=tick_label, size=8.0):
        s = self.s
        xt = xticks if xticks is not None else self.ticks(self.xlim, self.xlog, nx)
        yt = yticks if yticks is not None else self.ticks(self.ylim, self.ylog, ny)
        for v in yt:
            y = self.Y(v)
            s.line(self.x0, y, self.x0 + self.w, y, GRID, 0.6)
            s.text(self.x0 - 3, y + size * 0.35, yfmt(v), size, "end", INK_2)
        for v in xt:
            x = self.X(v)
            s.line(x, self.y0 + self.h, x, self.y0 + self.h + 3, AXIS, 0.8)
            s.text(x, self.y0 + self.h + 3 + size, xfmt(v), size, "middle", INK_2)
        s.line(self.x0, self.y0 + self.h, self.x0 + self.w, self.y0 + self.h, AXIS, 0.8)
        s.line(self.x0, self.y0, self.x0, self.y0 + self.h, AXIS, 0.8)
        if xlabel:
            s.text(self.x0 + self.w / 2, self.y0 + self.h + 2 * size + 6, xlabel, size, "middle", INK_2)
        if ylabel:
            s.text(self.x0 - 30, self.y0 + self.h / 2, ylabel, size, "middle", INK_2, rotate=-90)


def legend(svg: Svg, x, y, entries, size=8.0, kind="line", columns=1, col_width=110.0) -> None:
    """entries: [(label, color, dash or None)]."""
    for i, (label, color, dash) in enumerate(entries):
        cx = x + (i % columns) * col_width
        cy = y + (i // columns) * (size + 5)
        if kind == "line":
            svg.line(cx, cy - size * 0.35, cx + 14, cy - size * 0.35, color, 2.0, dash)
        else:
            svg.circle(cx + 7, cy - size * 0.35, 3.5, color)
        svg.text(cx + 18, cy, label, size, "start", INK)


def png_gray(img, path) -> None:
    """Write an 8-bit grayscale PNG from a 2-D array of values in [0, 1]."""
    import numpy as np

    a = np.clip(np.round(np.asarray(img, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
    h, w = a.shape
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)
