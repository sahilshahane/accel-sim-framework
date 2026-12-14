#!/usr/bin/env python3
"""Why replication costs when shared data is written (FDTD-2D, PageRank):
one replica's life when the owner writes the line soon after it is made.
Animated GIF plus one SVG per step (1-5) for slides.

Invalidate-on-write replication on top of SM80_A100_AFM, threshold drawn as 3
to keep it short (as in gen_replication_animation.py):
  1  the 3rd forwarded read fills a replica at home (no extra message: the
     fill rides on the owner's reply)
  2  one home read hits the replica: one NoC round trip saved
  3  the owner gets a store to the line: it holds the store and sends
     REPLICA_UPDATE (drop) to home (park_replica_write, new_replica_update)
  4  home drops the replica, starts the cooldown and acks; the ack releases
     the store, one NoC round trip late (apply_replica_update,
     apply_replica_ack)
  5  during the cooldown the next home read is forwarded across the NoC again
A tally in the caption counts, for this one replica, reads saved against NoC
messages added and stores held. The closing caption quotes FDTD-2D at
threshold 6 (Benchmark/afm_experiments/runs/thr6/fdtd2d/out.log):
12,550 replicas, all dropped by an owner write (l2_replica_drops_owner_write),
17,104 replica hits (1.36 per replica), 50,118 stores held.

Drawing primitives, geometry and style come from gen_replication_animation.py
(this script swaps in its own caption).

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_replica_cost_animation.py [out_dir]
out_dir defaults to explanations/diagrams/replication/ and receives
replica_cost_animation.gif and replica_cost_step_{1..5}.svg.
"""
import os
import sys

import numpy as np
from PIL import Image

import gen_replication_animation as g

STEPS = "12345"


# ---------------------------------------------------------------- caption
def draw_caption(d, step, title, body, tally):
    """Caption card with step dots and the cost tally on the right."""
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
    lines = g.wrap(body, bf, 1060)
    assert len(lines) <= 2, f"caption {step} needs {len(lines)} lines"
    for i, ln in enumerate(lines):
        draw_text(d, (x0 + 30, y0 + 96 + i * 34), ln, bf, fill=g.TEXT_GREY,
                  anchor="lm")
    for i, L in enumerate(STEPS):
        cx = x1 - 30 - (len(STEPS) - 1 - i) * 34
        on = L == step
        r = 12
        d.ellipse([s(cx - r), s(y0 + 38 - r), s(cx + r), s(y0 + 38 + r)],
                  fill=g.NAVY if on else "white", outline=g.NAVY, width=s(2))
        draw_text(d, (cx, y0 + 39), L, font(g.ARIAL_B, 15),
                  fill="white" if on else g.NAVY)
    # tally for this one replica, bottom right
    saved, msgs, held = tally
    lf, vf = font(g.ARIAL, 21), font(g.ARIAL_B, 21)
    tx = 1615
    rows = (("Reads saved", saved, g.GREEN_LINE),
            ("Extra NoC messages", msgs, g.RED),
            ("Stores held", held, g.RED))
    for i, (lab, v, col) in enumerate(rows):
        y = y0 + 84 + i * 25
        draw_text(d, (tx - 30, y), lab, lf, fill=g.TEXT_GREY, anchor="rm")
        draw_text(d, (tx, y), str(v), vf, fill=col if v else "#808080",
                  anchor="mm")


g.draw_caption = draw_caption  # g.paint looks it up at call time

CAP = {
    "1": ("1", "A replica is made",
          "Home has forwarded 3 reads of 0x001 (threshold 3 here): the "
          "owner's reply also fills a replica in home's L2."),
    "2": ("2", "It is read once",
          "One home read hits the replica in home's L2: one NoC round trip "
          "saved. In FDTD-2D a replica serves 1.36 reads on average."),
    "3": ("3", "The owner writes the line",
          "FDTD-2D rewrites its arrays every time step. The store is held at "
          "the owner, and a drop message crosses the NoC to home."),
    "4": ("4", "Drop, cooldown, ack",
          "Home drops the replica and starts a 100K-cycle cooldown. The ack "
          "crosses back and releases the store, one NoC round trip late."),
    "5": ("5", "Back to remote reads",
          "Home reads cross the NoC again until the cooldown ends. FDTD-2D: "
          "12,550 replicas, all dropped by writes; 50,118 stores held."),
}


def cap(step, tally):
    return CAP[step] + (tally,)


def build():
    st = g.initial_state()
    L, P, full = g.L, g.P, g.full
    st["dir_reads"] = 2

    # 1: the flagged forwarded read and its reply fill the replica
    t = (0, 0, 0)
    c = cap("1", t)
    g.emit(st, [], c, 1400)
    st["reads_hilite"] = True
    done = g.forwarded_read(st, c, n_req=8,
                            req_label="read + replica request", flagged=True)
    st["dir_replica"] = "PENDING"
    g.emit(st, done, c, 700)
    st["p1_replicated"] = ["0x001"]
    rl = [L((820, g.LANE_REP + 22), "data reply", color=g.BLUE, size=27)]
    total = 12
    for i in range(1, total + 1):
        g.emit(st, done + rl + [full(g.P_REPLY[:2], g.BLUE),
                                lambda d, p=i / total: g.draw_path(
                                    d, g.P_REPLY[1:], p, g.BLUE)], c, 55)
    fill_lbl = [L((485, 400), "fill (clean)", color=g.GREEN_LINE,
                  anchor="lm", size=27)]
    done = done + rl + [full(g.P_REPLY, g.BLUE)]
    g.animate(st, done + fill_lbl, P(g.P_REPLICA_FILL, g.GREEN_LINE), c,
              n=8)
    st["p0_row2"] = ("0x001", "0xB", g.GREEN)
    st["dir_replica"] = "PRESENT"
    st["dir_row_hilite"] = False
    st["reads_hilite"] = False
    done = done + fill_lbl + [full(g.P_REPLICA_FILL, g.GREEN_LINE)]
    g.emit(st, done, c, 1800, snap=True)
    g.clear(st)

    # 2: one local hit
    t = (1, 0, 0)
    c = cap("2", t)
    hit = L((272, 322), "replica hit", color=g.GREEN_LINE, anchor="lm",
            size=26)
    g.animate(st, [], P(g.P_LOCAL_HIT, g.GREEN_LINE), c, n=6)
    st["p0_row2_flash"] = True
    g.emit(st, [full(g.P_LOCAL_HIT, g.GREEN_LINE), hit], c, 2200, snap=True)
    st["p0_row2_flash"] = False

    # 3: a store reaches the owner, is held, drop message to home
    c = cap("3", (1, 0, 0))
    stl = [L((1595, 322), "store", color=g.BLACK, anchor="lm", size=26)]
    g.emit(st, [], c, 900)
    g.animate(st, stl, P(g.P_ST, g.BLACK), c, n=6)
    st["p1_row_flash"] = True
    st["held"] = ["ST 0x001"]
    base = stl + [full(g.P_ST, g.BLACK)]
    c = cap("3", (1, 0, 1))
    g.emit(st, base, c, 1100)
    upd = [L((1257, g.LANE_REQ - 24), "REPLICA_UPDATE (drop)", color=g.RED,
             size=27)]
    g.animate(st, base + upd, P(g.P_UPDATE, g.RED), c, n=14)
    done = base + upd + [full(g.P_UPDATE, g.RED)]
    st["dir_row_hilite"] = True
    c = cap("3", (1, 1, 1))
    g.emit(st, done, c, 1600, snap=True)

    # 4: home drops the replica, cooldown, ack releases the store
    c = cap("4", (1, 1, 1))
    st["p0_row2_strike"] = True
    g.emit(st, done, c, 1200)
    st["p0_row2"] = None
    st["p0_row2_strike"] = False
    st["dir_replica"] = "NONE"
    st["cooldown"] = True
    g.emit(st, done, c, 1200)
    ack = [L((1257, g.LANE_REP + 22), "ACK", color=g.BLUE, size=27)]
    g.animate(st, done + ack, P(g.P_ACK, g.BLUE), c, n=14)
    done = done + ack + [full(g.P_ACK, g.BLUE)]
    c = cap("4", (1, 2, 1))
    st["held"] = []
    st["p1_data"] = ("0xD", g.RED)
    st["p1_replicated"] = []
    g.emit(st, done, c, 1800, snap=True)
    g.clear(st)

    # 5: during the cooldown, the next home read crosses the NoC again
    c = cap("5", (1, 2, 1))
    g.emit(st, [], c, 900)
    done = g.forwarded_read(st, c, n_req=8)
    done = g.reply(st, done, c, n=12)
    g.emit(st, done, c, 4500, snap=True)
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
             g.BLUE, g.PENDING, g.HILITE, g.NAVY, g.CARD, g.CARD_EDGE,
             g.TEXT_GREY, "#E2E8F0", "#B4F0BE", "#C55A11", "#00803A",
             "#808080"]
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
        os.path.normpath(os.path.join(here, "..", "replication"))
    os.makedirs(out_dir, exist_ok=True)
    build()
    assert sorted(g.snaps) == list(STEPS), sorted(g.snaps)
    for step, (st, overlay, caption) in sorted(g.snaps.items()):
        path = os.path.join(out_dir, f"replica_cost_step_{step}.svg")
        with open(path, "w") as fh:
            fh.write(g.render_svg(st, overlay, caption))
        print(path)
    write_gif(os.path.join(out_dir, "replica_cost_animation.gif"))


if __name__ == "__main__":
    main()
