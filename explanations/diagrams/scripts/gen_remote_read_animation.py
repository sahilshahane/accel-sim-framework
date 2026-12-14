#!/usr/bin/env python3
"""The gap AFM leaves: the home partition reads a line that migrated away,
and every such read crosses the coherent NoC twice. Animated GIF plus one SVG
per step (1-4) for slides. AFM only (SM80_A100_AFM, no replication): the
directory shows only what AFM keeps (tag, owner, valid).

Steps follow gpgpu-sim src/gpgpu-sim/l2cache.cc (route_migration_read):
  1  a read from home's SMs misses home's L2; the migration directory hits
  2  the directory forwards the read across the NoC to the owner
  3  the owner's L2 hits and the data reply crosses the NoC back to the SM
  4  every home read of the line pays this while the line stays migrated
Latency bar: measured averages of 2MM under AFM (Benchmark/afm_experiments/
runs/afm/2mm/out.log, l2_read_path): a forwarded read served by the owner
(fwd_owner_hit) 483 cycles, a local L2 hit (local_hit) 328 cycles, issue to
SM. The bar grows with the animation; only those two end values are data.

Drawing primitives, geometry and style come from gen_replication_animation.py
(this script swaps in its own paint() and caption).

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_remote_read_animation.py [out_dir]
out_dir defaults to explanations/diagrams/remote_read/ and receives
remote_read_animation.gif and remote_read_step_{1..4}.svg.
"""
import os
import sys

import numpy as np
from PIL import Image

import gen_replication_animation as g

FWD_CYCLES = 483    # 2MM, AFM: l2_read_path[fwd_owner_hit] average
LOCAL_CYCLES = 328  # 2MM, AFM: l2_read_path[local_hit] average
SCALE_CYCLES = 520  # cycles that fill the bar track
STEPS = "1234"

DIR3_X = [735, 862, 990, 1120]  # directory columns: Tag, Owner, Valid


# ---------------------------------------------------------------- caption
def draw_caption(d, step, title, body, frac, show_local):
    s, font, draw_text = g.s, g.font, g.draw_text
    x0, y0, x1, y1 = 130, g.CAP_Y[0], 1665, g.CAP_Y[1]
    d.rounded_rectangle([s(x0), s(y0), s(x1), s(y1)], radius=s(10),
                        fill=g.CARD, outline=g.CARD_EDGE, width=s(2))
    g.circled(d, x0 + 42, y0 + 38, step, r=21, fill=g.NAVY)
    draw_text(d, (x0 + 78, y0 + 38), title, font(g.ARIAL_B, 30),
              fill=g.NAVY, anchor="lm")
    d.line([s(x0 + 24), s(y0 + 70), s(x1 - 24), s(y0 + 70)],
           fill="#E2E8F0", width=s(2))
    bf = font(g.ARIAL, 25)
    lines = g.wrap(body, bf, 960)
    assert len(lines) <= 2, f"caption {step} needs {len(lines)} lines"
    for i, ln in enumerate(lines):
        draw_text(d, (x0 + 30, y0 + 96 + i * 34), ln, bf, fill=g.TEXT_GREY,
                  anchor="lm")
    # step progress dots, top right
    for i, L in enumerate(STEPS):
        cx = x1 - 30 - (len(STEPS) - 1 - i) * 34
        on = L == step
        r = 12
        d.ellipse([s(cx - r), s(y0 + 38 - r), s(cx + r), s(y0 + 38 + r)],
                  fill=g.NAVY if on else "white", outline=g.NAVY, width=s(2))
        draw_text(d, (cx, y0 + 39), L, font(g.ARIAL_B, 15),
                  fill="white" if on else g.NAVY)
    # latency bars, bottom right
    lf, vf = font(g.ARIAL, 21), font(g.ARIAL_B, 21)
    bx0, bw = 1300, 270

    def bar(y, label, cycles, color, show_value):
        draw_text(d, (bx0 - 12, y), label, lf, fill=g.TEXT_GREY, anchor="rm")
        d.rectangle([s(bx0), s(y - 9), s(bx0 + bw), s(y + 9)],
                    fill="#E2E8F0")
        w = bw * min(cycles, SCALE_CYCLES) / SCALE_CYCLES
        if w > 0:
            d.rectangle([s(bx0), s(y - 9), s(bx0 + w), s(y + 9)], fill=color)
        if show_value:
            draw_text(d, (bx0 + bw + 10, y), f"{cycles:.0f}", vf,
                      fill=color, anchor="lm")

    done = frac >= 1.0
    bar(y0 + 96, "via NoC", FWD_CYCLES * frac, g.RED, done)
    if show_local:
        bar(y0 + 130, "local hit", LOCAL_CYCLES, "#808080", True)


# ---------------------------------------------------------------- scene
def paint(d, st, overlay, caption):
    s, font, draw_text, label = g.s, g.font, g.draw_text, g.label
    tf = font(g.NARROW_BI, 40)
    draw_text(d, ((g.P0_L2_X[0] + g.DIR_X[-1]) / 2, 32),
              "GPU Partition 0  (home of 0x001)", tf)
    draw_text(d, ((g.P1_L2_X[0] + g.P1_L2_X[-1]) / 2, 32),
              "GPU Partition 1  (owner)", tf)
    sf = font(g.NARROW_I, 37)
    draw_text(d, ((g.P0_L2_X[0] + g.P0_L2_X[-1]) / 2, 96), "L2 Cache Bank",
              sf)
    draw_text(d, ((DIR3_X[0] + DIR3_X[-1]) / 2, 96), "Migration Directory",
              sf)
    draw_text(d, ((g.P1_L2_X[0] + g.P1_L2_X[-1]) / 2, 96), "L2 Cache Bank",
              sf)

    g._dash(d, (s(g.DIVIDER_X), 0), (s(g.DIVIDER_X), s(g.NOC_Y[1] + 12)),
            g.BLACK, s(4), s(18), s(10))
    d.rounded_rectangle([s(130), s(g.NOC_Y[0]), s(1665), s(g.NOC_Y[1])],
                        radius=s(14), fill=g.NOC, outline=g.BLACK, width=s(3))
    draw_text(d, (142, g.NOC_Y[1] - 17), "Coherence NoC  (94 cycles each way)",
              font(g.NARROW_BI, 32), anchor="lm")

    # Home's L2 has no copy of 0x001: it migrated away.
    g.draw_table(d, g.P0_L2_X, ["Tag", "Cache Line"],
                 [(["0x003", "0xC"], None, False), (["", ""], None, False)])
    fill = g.HILITE if st["dir_row_hilite"] else g.GREEN
    g.draw_table(d, DIR3_X, ["Tag", "Owner", "Valid"],
                 [(["0x001", "1", "1"], fill, False),
                  (["", "", ""], None, False)], bold_cols=(1,), hsize=28)
    g.draw_table(d, g.P1_L2_X, ["Tag", "Comp. CL."],
                 [(["0x000", "0xA"], None, False),
                  (["0x001", st["p1_data"]], g.GREEN, st["p1_row_flash"])])

    bf = font(g.NARROW, 36)
    g.draw_box(d, 130, 345, 300, 442, ["SMs"], bf)
    g.draw_box(d, 1495, 345, 1665, 442, ["SMs"], bf)

    for fn in overlay:
        fn(d)
    draw_caption(d, *caption)


g.paint = paint  # g.render / g.render_svg look paint up at call time

CAP = {
    "1": ("1", "Home read misses",
          "An SM in partition 0 reads 0x001. It migrated to partition 1, so "
          "home's L2 misses; the directory hits: owner 1."),
    "2": ("2", "Forwarded across the NoC",
          "The directory forwards the read to the owner, partition 1: the "
          "request crosses the coherence NoC."),
    "3": ("3", "The owner replies across the NoC",
          "The owner's L2 hits and the data reply crosses the NoC back to "
          "home's SM: two NoC trips for one read."),
    "4": ("4", "Every home read pays this",
          "483 cycles vs 328 for a local L2 hit (2MM, AFM, average): +47% "
          "on every home read while the line stays migrated."),
}


def cap(step, frac, show_local=False):
    return CAP[step] + (frac, show_local)


def grow(st, static, pts, color, step, f0, f1, n=12, ms=55, **kw):
    """Draw pts growing over n frames while the latency bar goes f0 -> f1."""
    for i in range(1, n + 1):
        p = i / n
        g.emit(st, static + [lambda d, p=p: g.draw_path(d, pts, p, color,
                                                         **kw)],
               cap(step, f0 + (f1 - f0) * p), ms)
    return static + [lambda d: g.draw_path(d, pts, 1, color, **kw)]


def build():
    st = g.initial_state()
    L = g.L
    miss = L((228, 322), "miss", color=g.RED, anchor="lm", size=26)
    dirhit = L((702, 356), "dir. hit: owner 1", size=26)
    fwd = L((1257, g.LANE_REQ - 24), "forwarded read", size=27)
    rep = L((820, g.LANE_REP + 22), "data reply", color=g.BLUE, size=27)

    # 1: miss at home, directory lookup
    g.emit(st, [], cap("1", 0.0), 1500)
    done = grow(st, [], g.P_SM_TO_L2, g.BLACK, "1", 0.0, 0.12, n=6)
    done.append(miss)
    st["dir_row_hilite"] = True
    done = grow(st, done, g.P_L2_TO_DIR, g.BLACK, "1", 0.12, 0.22)
    done.append(dirhit)
    g.emit(st, done, cap("1", 0.22), 1400, snap=True)

    # 2: forwarded across the NoC
    done = grow(st, done + [fwd], g.P_FWD, g.BLACK, "2", 0.22, 0.55, n=16)
    st["p1_row_flash"] = True
    g.emit(st, done, cap("2", 0.55), 1400, snap=True)

    # 3: reply across the NoC
    done = grow(st, done + [rep], g.P_REPLY, g.BLUE, "3", 0.55, 1.0, n=18)
    g.emit(st, done, cap("3", 1.0), 1600, snap=True)

    # 4: compare with a local hit
    g.emit(st, done, cap("4", 1.0, show_local=True), 4500, snap=True)
    g.clear(st)


def write_gif(path):
    """Same palette handling as gen_replication_animation.main()."""
    frames, durations = g.frames, g.durations
    W, H = g.W, g.H
    keys = [frames[i] for i in range(0, len(frames),
                                     max(1, len(frames) // 12))]
    mosaic = Image.new("RGB", (W, H * len(keys)))
    for i, k in enumerate(keys):
        mosaic.paste(k, (0, H * i))
    auto = mosaic.quantize(colors=200, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.NONE).getpalette()[:200 * 3]
    exact = ["#FFFFFF", g.BLACK, g.GREY, g.GREEN, g.GREEN_LINE, g.RED, g.NOC,
             g.BLUE, g.HILITE, g.NAVY, g.CARD, g.CARD_EDGE, g.TEXT_GREY,
             "#E2E8F0", "#808080"]
    flat = []
    for c in exact:
        flat += [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    palette = (flat + auto)[:256 * 3]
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
    pal[0].save(path, save_all=True, append_images=pal[1:],
                duration=durations, loop=0, optimize=True, disposal=1)
    print(f"{path}: {len(frames)} frames, {sum(durations) / 1000:.1f} s")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.normpath(os.path.join(here, "..", "remote_read"))
    os.makedirs(out_dir, exist_ok=True)
    build()
    assert sorted(g.snaps) == list(STEPS), sorted(g.snaps)
    for step, (st, overlay, caption) in sorted(g.snaps.items()):
        path = os.path.join(out_dir, f"remote_read_step_{step}.svg")
        with open(path, "w") as fh:
            fh.write(g.render_svg(st, overlay, caption))
        print(path)
    write_gif(os.path.join(out_dir, "remote_read_animation.gif"))


if __name__ == "__main__":
    main()
