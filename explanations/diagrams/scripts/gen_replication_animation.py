#!/usr/bin/env python3
"""How L2 replication works in the current implementation: animated GIF
plus one SVG per step (A-F) for slides.

Shows invalidate-on-write replication (on top of SM80_A100_AFM), with the
threshold drawn as 3 to keep the animation short:
  -l2_replication_enabled 1 -l2_replication_invalidate 1
  -l2_replication_threshold 3 -l2_replication_window 10000 (default)
  -l2_replication_cooldown 100000

Steps follow gpgpu-sim src/gpgpu-sim/l2cache.cc:
  A  home read misses, directory forwards it to the owner
     (route_migration_read, count_forward_for_replica)
  B  3rd forwarded read in the window: entry goes PENDING, that read is
     flagged
  C  owner serves it from its owned line and marks the line replicated;
     the reply also fills home's L2 clean (on_replica_fill_reply, fill_clean)
  D  later home reads hit the replica locally (l2_replica_hits)
  E  a store reaches the owner: it is held (park_replica_write) and a
     REPLICA_UPDATE with drop is sent home (new_replica_update)
  F  home drops the replica, starts the cooldown and acks
     (apply_replica_update, drop_replica); the ack releases the store
     (apply_replica_ack)

Style copied from the migration animation on slide 9 of
"CS 691_ RnD-1.pptx" (ppt/media/image5.gif).

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_replication_animation.py [out_dir]
out_dir defaults to explanations/diagrams/replication/ and receives
replication_animation.gif (all steps), replication_step_{A..F}.svg, and one
GIF per slide: replication_fill.gif (A-D, slide "fill") and
replication_invalidate.gif (E-F, slide "invalidate").
"""
import copy
import math
import os
import sys
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1681, 790
SS = 2  # supersampling factor

FONT_DIR = "/usr/share/fonts/truetype/"
NARROW = FONT_DIR + "liberation/LiberationSansNarrow-Regular.ttf"
NARROW_I = FONT_DIR + "liberation/LiberationSansNarrow-Italic.ttf"
NARROW_BI = FONT_DIR + "liberation/LiberationSansNarrow-BoldItalic.ttf"
NARROW_B = FONT_DIR + "liberation/LiberationSansNarrow-Bold.ttf"
ARIAL = FONT_DIR + "msttcorefonts/arial.ttf"
ARIAL_B = FONT_DIR + "msttcorefonts/arialbd.ttf"

# Colours sampled from the slide-9 animation and the slide's step cards.
BLACK = "#000000"
GREY = "#D9D9D9"
GREEN = "#84E291"
GREEN_LINE = "#00B050"
RED = "#FF0000"
NOC = "#FFC000"
BLUE = "#0070C0"
PENDING = "#F8CBAD"
HILITE = "#FFE699"
NAVY = "#14213D"
CARD = "#F8FAFC"
CARD_EDGE = "#CBD5E1"
TEXT_GREY = "#4A5568"

_fonts = {}


def font(path, size):
    key = (path, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(path, size * SS)
    return _fonts[key]


def s(v):
    return v * SS


# ---------------------------------------------------------------- geometry
ROW_Y = [123, 165, 205, 245, 297]  # header, row1, row2, dots, bottom

P0_L2_X = [130, 300, 695]
DIR_X = [735, 828, 912, 985, 1120]
P1_L2_X = [1180, 1380, 1665]

DIVIDER_X = 1150
NOC_Y = (468, 600)
LANE_REQ = 518
LANE_REP = 562
CAP_Y = (622, 778)

# Paths (logical coordinates).
P_SM_TO_L2 = [(215, 345), (215, 299)]
P_L2_TO_DIR = None  # curve, built below
P_FWD = [(1060, 299), (1060, LANE_REQ), (1455, LANE_REQ), (1455, 299)]
P_REPLY = [(1490, 299), (1490, LANE_REP), (175, LANE_REP), (175, 442)]
P_REPLICA_FILL = [(470, LANE_REP), (470, 299)]
P_LOCAL_HIT = [(255, 345), (255, 299)]
P_ST = [(1580, 345), (1580, 299)]
P_UPDATE = [(1455, 299), (1455, LANE_REQ), (1040, LANE_REQ), (1040, 299)]
P_ACK = [(1085, 299), (1085, LANE_REP), (1490, LANE_REP), (1490, 299)]


def bezier(p0, p1, p2, n=30):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in (i / n for i in range(n + 1))]


P_L2_TO_DIR = bezier((620, 299), (700, 380), (785, 299))


# ---------------------------------------------------------------- state
def initial_state():
    return {
        "p0_row2": None,          # None or (tag, data, fill)
        "p0_row2_strike": False,
        "p0_row2_flash": False,
        "dir_reads": 0,
        "dir_replica": "NONE",
        "dir_row_hilite": False,
        "reads_hilite": False,
        "cooldown": False,
        "p1_data": "0xB",
        "p1_replicated": [],      # owner's m_owned_replicated
        "p1_row_flash": False,
        "held": [],
    }


# ---------------------------------------------------------------- drawing
def draw_text(d, xy, text, f, fill=BLACK, anchor="mm"):
    d.text((s(xy[0]), s(xy[1])), text, font=f, fill=fill, anchor=anchor)


def draw_table(d, xs, header, rows, bold_cols=(), hsize=32):
    """rows: list of (cells, fill, outline_thick)."""
    x0, x1 = xs[0], xs[-1]
    y = ROW_Y
    lw = s(3)
    # body (rows + dots row) grey by default
    d.rectangle([s(x0), s(y[1]), s(x1), s(y[4])], fill=GREY)
    d.rectangle([s(x0), s(y[0]), s(x1), s(y[1])], fill="white")
    for i, (cells, fill, thick) in enumerate(rows):
        top, bot = y[1 + i], y[2 + i]
        if fill:
            d.rectangle([s(x0), s(top), s(x1), s(bot)], fill=fill)
    # grid
    for i in range(1, 4):
        d.line([s(x0), s(y[i]), s(x1), s(y[i])], fill=BLACK, width=lw)
    for xi in range(1, len(xs) - 1):
        d.line([s(xs[xi]), s(y[0]), s(xs[xi]), s(y[3])], fill=BLACK,
               width=lw)
    d.rectangle([s(x0), s(y[0]), s(x1), s(y[4])], outline=BLACK, width=lw)
    hf = font(NARROW_I, hsize)
    hbf = font(NARROW_BI, hsize)
    for i, h in enumerate(header):
        cx = (xs[i] + xs[i + 1]) / 2
        draw_text(d, (cx, (y[0] + y[1]) / 2), h,
                  hbf if i in bold_cols else hf)
    cf = font(NARROW, 31)
    for r, (cells, fill, thick) in enumerate(rows):
        cy = (y[1 + r] + y[2 + r]) / 2
        for i, c in enumerate(cells):
            if c:
                cx = (xs[i] + xs[i + 1]) / 2
                col = c[1] if isinstance(c, tuple) else BLACK
                txt = c[0] if isinstance(c, tuple) else c
                draw_text(d, (cx, cy), txt, cf, fill=col)
        if thick:
            d.rectangle([s(x0 - 3), s(y[1 + r] - 3), s(x1 + 3),
                         s(y[2 + r] + 3)], outline=RED, width=s(5))
    # vertical dots
    cx = (x0 + x1) / 2
    for k in range(3):
        cy = y[3] + 16 + k * 9
        d.ellipse([s(cx - 2.2), s(cy - 2.2), s(cx + 2.2), s(cy + 2.2)],
                  fill=BLACK)


def draw_box(d, x0, y0, x1, y1, lines, f, step=38):
    d.rectangle([s(x0), s(y0), s(x1), s(y1)], fill="white", outline=BLACK,
                width=s(3))
    n = len(lines)
    for i, ln in enumerate(lines):
        if isinstance(ln, tuple):
            txt, col, ff = ln
        else:
            txt, col, ff = ln, BLACK, f
        cy = (y0 + y1) / 2 + (i - (n - 1) / 2) * step
        draw_text(d, ((x0 + x1) / 2, cy), txt, ff, fill=col)


def draw_path(d, pts, p, color, width=6, dashed=False, head=True):
    """Draw the first fraction p of polyline pts, with an arrowhead."""
    if p <= 0:
        return
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    total = sum(seg)
    remain = total * min(p, 1.0)
    out = [pts[0]]
    for i, L in enumerate(seg):
        if remain >= L:
            out.append(pts[i + 1])
            remain -= L
        else:
            f = remain / L if L else 0
            a, b = pts[i], pts[i + 1]
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
            break
    sp = [(s(x), s(y)) for x, y in out]
    if dashed:
        for i in range(len(sp) - 1):
            _dash(d, sp[i], sp[i + 1], color, s(width))
    else:
        d.line(sp, fill=color, width=s(width), joint="curve")
    if head and len(out) >= 2:
        (x0, y0), (x1, y1) = out[-2], out[-1]
        if (x0, y0) == (x1, y1):
            return
        ang = math.atan2(y1 - y0, x1 - x0)
        L, Wd = 22, 12
        tip = (x1, y1)
        left = (x1 - L * math.cos(ang) + Wd * math.sin(ang),
                y1 - L * math.sin(ang) - Wd * math.cos(ang))
        right = (x1 - L * math.cos(ang) - Wd * math.sin(ang),
                 y1 - L * math.sin(ang) + Wd * math.cos(ang))
        d.polygon([(s(x), s(y)) for x, y in (tip, left, right)], fill=color)


def _dash(d, a, b, color, width, on=None, off=None):
    on = on or s(16)
    off = off or s(10)
    L = math.dist(a, b)
    if L == 0:
        return
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    t = 0
    while t < L:
        e = min(t + on, L)
        d.line([(a[0] + ux * t, a[1] + uy * t),
                (a[0] + ux * e, a[1] + uy * e)], fill=color, width=width)
        t = e + off


def circled(d, cx, cy, letter, r=19, fill=BLACK):
    d.ellipse([s(cx - r), s(cy - r), s(cx + r), s(cy + r)], fill=fill)
    draw_text(d, (cx, cy + 1), letter, font(ARIAL_B, 24), fill="white")


def wrap(text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if f.getlength(t) <= s(width):
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_caption(d, letter, title, body):
    x0, y0, x1, y1 = 130, CAP_Y[0], 1665, CAP_Y[1]
    d.rounded_rectangle([s(x0), s(y0), s(x1), s(y1)], radius=s(10),
                        fill=CARD, outline=CARD_EDGE, width=s(2))
    circled(d, x0 + 42, y0 + 38, letter, r=21, fill=NAVY)
    draw_text(d, (x0 + 78, y0 + 38), title, font(ARIAL_B, 30), fill=NAVY,
              anchor="lm")
    d.line([s(x0 + 24), s(y0 + 70), s(x1 - 24), s(y0 + 70)], fill="#E2E8F0",
           width=s(2))
    bf = font(ARIAL, 25)
    for i, ln in enumerate(wrap(body, bf, x1 - x0 - 60)[:2]):
        draw_text(d, (x0 + 30, y0 + 96 + i * 34), ln, bf, fill=TEXT_GREY,
                  anchor="lm")
    # step progress dots, top right
    for i, L in enumerate("ABCDEF"):
        cx = x1 - 30 - (5 - i) * 34
        on = L == letter
        r = 12
        d.ellipse([s(cx - r), s(y0 + 38 - r), s(cx + r), s(y0 + 38 + r)],
                  fill=NAVY if on else "white", outline=NAVY, width=s(2))
        draw_text(d, (cx, y0 + 39), L, font(ARIAL_B, 15),
                  fill="white" if on else NAVY)


def label(d, xy, text, color=BLACK, anchor="mm", size=29, letter=None):
    f = font(NARROW_BI, size)
    if letter:
        w = f.getlength(text) / SS
        if anchor[0] == "l":
            circled(d, xy[0] + 17, xy[1], letter, r=17)
            draw_text(d, (xy[0] + 42, xy[1]), text, f, fill=color,
                      anchor="lm")
            return
        if anchor[0] == "r":
            circled(d, xy[0] - w - 27, xy[1], letter, r=17)
        else:
            circled(d, xy[0] - w / 2 - 27, xy[1], letter, r=17)
    draw_text(d, xy, text, f, fill=color, anchor=anchor)


class SvgDraw:
    """The ImageDraw calls the painters use, written out as SVG elements
    (coordinates in supersampled units; the viewBox scales them back)."""

    def __init__(self):
        self.el = []

    @staticmethod
    def _paint(fill, outline=None, width=0):
        a = f'fill="{fill or "none"}"'
        if outline:
            a += f' stroke="{outline}" stroke-width="{width}"'
        return a

    def rectangle(self, xy, fill=None, outline=None, width=1):
        (x0, y0, x1, y1) = xy
        self.el.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" '
                       f'height="{y1 - y0}" '
                       f'{self._paint(fill, outline, width)}/>')

    def rounded_rectangle(self, xy, radius=0, fill=None, outline=None,
                          width=1):
        (x0, y0, x1, y1) = xy
        self.el.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" '
                       f'height="{y1 - y0}" rx="{radius}" '
                       f'{self._paint(fill, outline, width)}/>')

    def ellipse(self, xy, fill=None, outline=None, width=1):
        (x0, y0, x1, y1) = xy
        self.el.append(f'<ellipse cx="{(x0 + x1) / 2}" cy="{(y0 + y1) / 2}" '
                       f'rx="{(x1 - x0) / 2}" ry="{(y1 - y0) / 2}" '
                       f'{self._paint(fill, outline, width)}/>')

    def line(self, pts, fill=None, width=1, joint=None):
        if len(pts) == 4 and not isinstance(pts[0], tuple):
            pts = [(pts[0], pts[1]), (pts[2], pts[3])]
        ps = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.el.append(f'<polyline points="{ps}" fill="none" stroke="{fill}" '
                       f'stroke-width="{width}" stroke-linejoin="round"/>')

    def polygon(self, pts, fill=None):
        ps = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.el.append(f'<polygon points="{ps}" fill="{fill}"/>')

    def text(self, xy, text, font=None, fill=BLACK, anchor="la"):
        # Baseline from the font metrics, as PIL places it: viewers
        # (PowerPoint included) ignore dominant-baseline.
        h = {"l": "start", "m": "middle", "r": "end"}[anchor[0]]
        dy = font.getbbox(text, anchor=anchor)[1] - \
            font.getbbox(text, anchor=anchor[0] + "s")[1]
        name = os.path.basename(font.path)
        if name.startswith("LiberationSansNarrow"):
            family = "'Liberation Sans Narrow', 'Arial Narrow', sans-serif"
        else:
            family = "Arial, 'Liberation Sans', sans-serif"
        style = ' font-style="italic"' if "Italic" in name else ""
        bold = "Bold" in name or name == "arialbd.ttf"
        weight = ' font-weight="bold"' if bold else ""
        self.el.append(f'<text x="{xy[0]:.1f}" y="{xy[1] + dy:.1f}" '
                       f'font-family="{family}" font-size="{font.size}"'
                       f'{style}{weight} fill="{fill}" text-anchor="{h}">'
                       f'{escape(text)}</text>')

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" '
                f'height="{H}" viewBox="0 0 {s(W)} {s(H)}">\n'
                f'<rect width="{s(W)}" height="{s(H)}" fill="white"/>\n'
                + "\n".join(self.el) + "\n</svg>\n")


def render(st, overlay, caption):
    img = Image.new("RGB", (s(W), s(H)), "white")
    paint(ImageDraw.Draw(img), st, overlay, caption)
    return img.resize((W, H), Image.LANCZOS)


def render_svg(st, overlay, caption):
    d = SvgDraw()
    paint(d, st, overlay, caption)
    return d.svg()


def paint(d, st, overlay, caption):

    # titles
    tf = font(NARROW_BI, 40)
    draw_text(d, ((P0_L2_X[0] + DIR_X[-1]) / 2, 32),
              "GPU Partition 0  (home of 0x001)", tf)
    draw_text(d, ((P1_L2_X[0] + P1_L2_X[-1]) / 2, 32),
              "GPU Partition 1  (owner)", tf)
    sf = font(NARROW_I, 37)
    draw_text(d, ((P0_L2_X[0] + P0_L2_X[-1]) / 2, 96), "L2 Cache Bank", sf)
    draw_text(d, ((DIR_X[0] + DIR_X[-1]) / 2, 96), "Migration Directory", sf)
    draw_text(d, ((P1_L2_X[0] + P1_L2_X[-1]) / 2, 96), "L2 Cache Bank", sf)

    # divider
    _dash(d, (s(DIVIDER_X), 0), (s(DIVIDER_X), s(NOC_Y[1] + 12)), BLACK,
          s(4), s(18), s(10))

    # NoC band
    d.rounded_rectangle([s(130), s(NOC_Y[0]), s(1665), s(NOC_Y[1])],
                        radius=s(14), fill=NOC, outline=BLACK, width=s(3))
    draw_text(d, (142, NOC_Y[1] - 17), "Coherence NoC", font(NARROW_BI, 32),
              anchor="lm")

    # P0 L2
    row2 = st["p0_row2"]
    # No replica flag in the line: the directory's Replica field says it is
    # one (memory_sub_partition checks m_migration_dir.contains(block)).
    rows = [(["0x003", "0xC"], None, False)]
    if row2:
        rows.append((list(row2[:2]), row2[2], st["p0_row2_flash"]))
    else:
        rows.append((["", ""], None, False))
    draw_table(d, P0_L2_X, ["Tag", "Cache Line"], rows)
    if st["p0_row2_strike"]:
        _dash(d, (s(P0_L2_X[0] - 15), s(225)), (s(P0_L2_X[-1] + 15), s(225)),
              RED, s(4))

    # directory
    rep = st["dir_replica"]
    rep_col = {"NONE": BLACK, "PENDING": "#C55A11", "PRESENT": "#00803A"}[rep]
    reads = (str(st["dir_reads"]), RED if st["reads_hilite"] else BLACK)
    dir_fill = HILITE if st["dir_row_hilite"] else GREEN
    draw_table(d, DIR_X, ["Tag", "Owner", "Reads", "Replica"],
               [(["0x001", "1", reads, (rep, rep_col) if rep == "NONE" else ""],
                 dir_fill, False),
                (["", "", "", ""], None, False)], bold_cols=(1, 3), hsize=28)
    # colour just the replica cell when pending / present
    if rep != "NONE":
        cell = PENDING if rep == "PENDING" else "#B4F0BE"
        d.rectangle([s(DIR_X[3] + 2), s(ROW_Y[1] + 2), s(DIR_X[4] - 2),
                     s(ROW_Y[2] - 2)], fill=cell)
        draw_text(d, ((DIR_X[3] + DIR_X[4]) / 2, (ROW_Y[1] + ROW_Y[2]) / 2),
                  rep, font(NARROW_B, 28), fill=rep_col)
    if st["cooldown"]:
        label(d, (1022, 372), "cooldown:", color=RED, size=26, anchor="rm")
        label(d, (1022, 404), "no replica for 100K cycles", color=RED,
              size=26, anchor="rm")

    # P1 L2
    p1 = [(["0x000", "0xA"], None, False),
          (["0x001", st["p1_data"]], GREEN, st["p1_row_flash"])]
    draw_table(d, P1_L2_X, ["Tag", "Comp. CL."], p1)

    # boxes
    bf = font(NARROW, 36)
    draw_box(d, 130, 345, 300, 442, ["SMs"], bf)
    draw_box(d, 1495, 345, 1665, 442, ["SMs"], bf)
    held = st["held"]
    # Owner-side replication state lives in the bank, not in the line
    # (m_owned_replicated, m_replica_pending in memory_sub_partition).
    empty = [("(none)", "#808080", font(NARROW_I, 26))]
    rl = [("Replicated lines", BLACK, font(NARROW_I, 27))]
    rl += [(h, RED, font(NARROW_B, 27)) for h in st["p1_replicated"]] or empty
    draw_box(d, 1180, 312, 1420, 384, rl, bf, step=30)
    hlines = [("Held writes", BLACK, font(NARROW_I, 27))]
    hlines += [(h, RED, font(NARROW_B, 27)) for h in held] or empty
    draw_box(d, 1180, 392, 1420, 460, hlines, bf, step=30)

    for fn in overlay:
        fn(d)

    draw_caption(d, *caption)


# ---------------------------------------------------------------- timeline
frames, durations = [], []
snaps = {}  # step letter -> (state, overlays, caption) drawn as its SVG
marks = {}  # step letter -> index of its first frame


def emit(st, overlay, caption, ms, snap=False):
    marks.setdefault(caption[0], len(frames))
    frames.append(render(st, overlay, caption))
    durations.append(ms)
    if snap:
        snaps[caption[0]] = (copy.deepcopy(st), list(overlay), caption)


def animate(st, static, path_fn, caption, n=12, ms=55, hold=0):
    """Grow path_fn(p) over n frames on top of the static overlays."""
    for i in range(1, n + 1):
        p = i / n
        emit(st, static + [lambda d, p=p: path_fn(d, p)], caption, ms)
    if hold:
        emit(st, static + [lambda d: path_fn(d, 1)], caption, hold)


def P(pts, color, **kw):
    return lambda d, p: draw_path(d, pts, p, color, **kw)


def full(pts, color, **kw):
    return lambda d: draw_path(d, pts, 1, color, **kw)


def L(*a, **k):
    return lambda d: label(d, *a, **k)


CAP = {
    "A": ("A", "Remote read: forwarded to the owner",
          "Line 0x001 has migrated to partition 1. A read from home's SMs "
          "misses home's L2; the migration directory forwards it to the "
          "owner and counts it (Reads)."),
    "B": ("B", "Threshold: ask for a replica",
          "3 forwarded reads within 10K cycles (threshold 3 in this example): the "
          "directory "
          "entry goes PENDING and this read itself is sent flagged as a "
          "replica request."),
    "C": ("C", "Replica fill",
          "The owner serves the flagged read from its own line and marks the "
          "line replicated. The reply goes to the SM and is also installed "
          "clean in home's L2: the entry is now PRESENT."),
    "D": ("D", "Local hits on the replica",
          "Later reads from home's SMs hit the replica in home's L2: no NoC "
          "trip. The owner is still the only writer of the line."),
    "E": ("E", "Write to a replicated line",
          "A store to 0x001 (from any SM) goes to the owner. The owner holds "
          "it and sends REPLICA_UPDATE with drop to home (invalidate-on-write)."),
    "F": ("F", "Invalidate, cooldown, ack",
          "Home invalidates the replica, starts a 100K-cycle cooldown and "
          "acks \"absent\". The ack releases the store; the line is "
          "owner-only again and home reads are forwarded as before."),
}


def forwarded_read(st, cap, n_req=10, fast=False, req_label=None,
                   flagged=False):
    """SM -> home L2 miss -> directory -> owner (request half)."""
    ms = 35 if fast else 55
    n = 3 if fast else n_req
    miss = L((228, 322), "miss", color=RED, anchor="lm", size=26)
    animate(st, [], P(P_SM_TO_L2, BLACK), cap, n=max(2, n // 2), ms=ms)
    st["dir_row_hilite"] = True
    base = [full(P_SM_TO_L2, BLACK), miss]
    animate(st, base, P(P_L2_TO_DIR, BLACK), cap, n=n, ms=ms)
    st["dir_reads"] += 1
    base = base + [full(P_L2_TO_DIR, BLACK),
                   L((702, 356), "dir. hit: owner 1", size=26)]
    if not fast:
        emit(st, base, cap, 450)
    lbl = req_label or "forwarded read"
    col = RED if flagged else BLACK
    req = [L((1257, LANE_REQ - 24), lbl, color=col, size=27)]
    st["p1_row_flash"] = False
    animate(st, base + req, P(P_FWD, BLACK, dashed=flagged), cap, n=n, ms=ms)
    st["p1_row_flash"] = True
    return base + req + [full(P_FWD, BLACK, dashed=flagged)]


def reply(st, prior, cap, fast=False, extra=None, n=14):
    ms = 35 if fast else 55
    n = 4 if fast else n
    rl = [L((820, LANE_REP + 22), "data reply", color=BLUE, size=27)]
    animate(st, prior + rl, P(P_REPLY, BLUE), cap, n=n, ms=ms)
    return prior + rl + [full(P_REPLY, BLUE)]


def clear(st):
    st["dir_row_hilite"] = False
    st["p1_row_flash"] = False
    st["p0_row2_flash"] = False
    st["reads_hilite"] = False


def build():
    st = initial_state()

    # A: one forwarded read, slowly
    cap = CAP["A"]
    emit(st, [], cap, 1500)
    done = forwarded_read(st, cap)
    emit(st, done, cap, 500)
    done = reply(st, done, cap)
    emit(st, done, cap, 1200, snap=True)
    clear(st)

    # read 2
    for _ in range(1):
        done = forwarded_read(st, cap, n_req=8)
        done = reply(st, done, cap, n=10)
        emit(st, done, cap, 600)
        clear(st)
    emit(st, [], cap, 600)

    # B: 3rd read hits the threshold
    cap = CAP["B"]
    emit(st, [], cap, 1200)
    miss = L((228, 322), "miss", color=RED, anchor="lm", size=26)
    animate(st, [], P(P_SM_TO_L2, BLACK), cap, n=5)
    st["dir_row_hilite"] = True
    base = [full(P_SM_TO_L2, BLACK), miss]
    animate(st, base, P(P_L2_TO_DIR, BLACK), cap, n=10)
    st["dir_reads"] = 3
    st["reads_hilite"] = True
    base = base + [full(P_L2_TO_DIR, BLACK)]
    thr = L((702, 356), "3 reads in 10K cycles", color=RED, size=26)
    emit(st, base + [thr], cap, 900)
    st["dir_replica"] = "PENDING"
    emit(st, base + [thr], cap, 1400)
    req = [L((1257, LANE_REQ - 24), "read + replica request", color=RED,
             size=27)]
    animate(st, base + [thr] + req, P(P_FWD, RED, dashed=True), cap, n=14)
    st["p1_row_flash"] = True
    done = base + [thr] + req + [full(P_FWD, RED, dashed=True)]
    emit(st, done, cap, 1000, snap=True)

    # C: owner marks replicated, reply also fills home L2
    cap = CAP["C"]
    st["p1_replicated"] = ["0x001"]
    owner = []
    emit(st, done + owner, cap, 1400)
    done = done + owner
    rl = [L((820, LANE_REP + 22), "data reply", color=BLUE, size=27)]
    # reply grows; once it passes x=470 the green branch grows too
    total = 14
    for i in range(1, total + 1):
        emit(st, done + rl + [full(P_REPLY[:2], BLUE),
                              lambda d, p=i / total: draw_path(
                                  d, P_REPLY[1:], p, BLUE)], cap, 55)
    fill_lbl = [L((485, 400), "fill (clean)", color=GREEN_LINE, anchor="lm",
                  size=27)]
    done = done + rl + [full(P_REPLY, BLUE)]
    animate(st, done + fill_lbl, P(P_REPLICA_FILL, GREEN_LINE), cap, n=8)
    st["p0_row2"] = ("0x001", "0xB", GREEN)
    st["dir_replica"] = "PRESENT"
    st["dir_row_hilite"] = False
    st["reads_hilite"] = False
    done = done + fill_lbl + [full(P_REPLICA_FILL, GREEN_LINE)]
    emit(st, done, cap, 2600, snap=True)
    clear(st)

    # D: local hits
    cap = CAP["D"]
    emit(st, [], cap, 600)
    hit = L((272, 322), "replica hit", color=GREEN_LINE, anchor="lm",
            size=26)
    noc = L((900, LANE_REQ), "no NoC traffic", color="#7F6000", size=30)
    for k in range(3):
        st["p0_row2_flash"] = False
        animate(st, [noc], P(P_LOCAL_HIT, GREEN_LINE), cap, n=5, ms=55)
        st["p0_row2_flash"] = True
        emit(st, [noc, full(P_LOCAL_HIT, GREEN_LINE), hit], cap, 650,
             snap=(k == 0))
        st["p0_row2_flash"] = False
        emit(st, [noc], cap, 250)
    emit(st, [noc], cap, 800)

    # E: store to the replicated line reaches the owner
    cap = CAP["E"]
    emit(st, [], cap, 1200)
    stl = [L((1595, 322), "store", color=BLACK, anchor="lm", size=26)]
    animate(st, stl, P(P_ST, BLACK), cap, n=6)
    st["p1_row_flash"] = True
    st["held"] = ["ST 0x001"]
    base = stl + [full(P_ST, BLACK)]
    emit(st, base, cap, 1400)
    upd = [L((1257, LANE_REQ - 24), "REPLICA_UPDATE (drop)", color=RED,
             size=27)]
    animate(st, base + upd, P(P_UPDATE, RED), cap, n=14)
    done = base + upd + [full(P_UPDATE, RED)]
    st["dir_row_hilite"] = True
    emit(st, done, cap, 1200, snap=True)

    # F: home invalidates, cooldown, ack releases the store
    cap = CAP["F"]
    st["p0_row2_strike"] = True
    emit(st, done, cap, 1300)
    st["p0_row2"] = None
    st["p0_row2_strike"] = False
    st["dir_replica"] = "NONE"
    st["cooldown"] = True
    emit(st, done, cap, 1300)
    ack = [L((1257, LANE_REP + 22), "ACK (replica absent)", color=BLUE,
             size=27)]
    animate(st, done + ack, P(P_ACK, BLUE), cap, n=14)
    done = done + ack + [full(P_ACK, BLUE)]
    emit(st, done, cap, 900, snap=True)
    st["held"] = []
    st["p1_data"] = ("0xD", RED)
    st["p1_replicated"] = []
    emit(st, done, cap,
         1500)
    clear(st)
    emit(st, [], cap, 3500)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.normpath(os.path.join(here, "..", "replication"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "replication_animation.gif")
    build()
    assert sorted(snaps) == list("ABCDEF"), sorted(snaps)
    for letter, (st, overlay, caption) in sorted(snaps.items()):
        path = os.path.join(out_dir, f"replication_step_{letter}.svg")
        with open(path, "w") as fh:
            fh.write(render_svg(st, overlay, caption))
        print(path)
    # One palette for all frames, so unchanged pixels stay identical and
    # the GIF encoder only stores the changed region of each frame.
    keys = [frames[i] for i in range(0, len(frames), max(1, len(frames) // 12))]
    mosaic = Image.new("RGB", (W, H * len(keys)))
    for i, k in enumerate(keys):
        mosaic.paste(k, (0, H * i))
    auto = mosaic.quantize(colors=200, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.NONE).getpalette()[:200 * 3]
    # Flat style colours first, exact, so median cut cannot merge them
    # (e.g. white into the caption card's near-white).
    exact = ["#FFFFFF", BLACK, GREY, GREEN, GREEN_LINE, RED, NOC, BLUE,
             PENDING, HILITE, NAVY, CARD, CARD_EDGE, TEXT_GREY, "#E2E8F0",
             "#B4F0BE", "#C55A11", "#00803A", "#7F6000", "#808080"]
    flat = []
    for c in exact:
        flat += [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    palette = (flat + auto)[:256 * 3]
    # Exact nearest-colour mapping: Image.quantize(palette=...) works at
    # reduced precision and maps white onto the card colour.
    pal_rgb = np.array(palette, dtype=np.int32).reshape(-1, 3)
    pal = []
    for f in frames:
        a = np.asarray(f, dtype=np.int32)
        packed = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
        uniq, inv = np.unique(packed.ravel(), return_inverse=True)
        u = np.stack([uniq >> 16, (uniq >> 8) & 255, uniq & 255], axis=1)
        dist = ((u[:, None, :] - pal_rgb[None, :, :]) ** 2).sum(axis=2)
        idx = dist.argmin(axis=1).astype(np.uint8)[inv].reshape(a.shape[:2])
        p = Image.fromarray(idx, mode="P")
        p.putpalette(palette)
        pal.append(p)
    save_gif(out, pal, durations)
    # One GIF per slide, cut where step E starts. The fill GIF ends on D
    # with the replica in place; hold it longer before the loop restarts.
    e = marks["E"]
    assert 0 < e < len(frames), e
    fill_ms = durations[:e]
    fill_ms[-1] = max(fill_ms[-1], 2500)
    save_gif(os.path.join(out_dir, "replication_fill.gif"), pal[:e], fill_ms)
    save_gif(os.path.join(out_dir, "replication_invalidate.gif"), pal[e:],
             durations[e:])


def save_gif(out, pal, durs):
    assert len(pal) == len(durs) and pal, (len(pal), len(durs))
    pal[0].save(out, save_all=True, append_images=pal[1:],
                duration=durs, loop=0, optimize=True, disposal=1)
    print(f"{out}: {len(pal)} frames, {sum(durs) / 1000:.1f} s")


if __name__ == "__main__":
    main()
