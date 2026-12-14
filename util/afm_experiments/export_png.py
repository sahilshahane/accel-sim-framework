#!/usr/bin/env python3
"""PNG copies of every slide chart and diagram, in explanations_png/.

explanations/ holds the SVGs (and GIFs) the generators write; this script
mirrors it into explanations_png/ as PNG, for slides and tools that need
raster images. It never writes into explanations/:

  * matplotlib generators (graphs, static diagrams) are run unchanged with
    Figure.savefig redirected: each figure is written once, as a 600 dpi PNG
    at the mirrored path (explanations/graphs/x/y.svg ->
    explanations_png/graphs/x/y.png). Their CSVs still go to
    explanations/graphs/data/ as usual (same content).
  * animation steps (written as SVG by their own renderer) are rasterized at
    4x with headless Chrome; the GIFs are copied.

Usage (repo root, .venv active):
  python util/afm_experiments/export_png.py [exp_root] [configs]
exp_root defaults to Benchmark/afm_experiments, configs to repl,thr6,thr8
(the configs the slides use).
"""
import os
import runpy
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(
    __file__)), "..", ".."))
SRC = os.path.join(ROOT, "explanations")
DST = os.path.join(ROOT, "explanations_png")
DPI = 600
STEP_SCALE = 4  # animation steps: 4x their SVG size
CHROME = shutil.which("google-chrome") or shutil.which("chromium")

_orig_savefig = Figure.savefig
written = []


def _png_savefig(self, fname, *args, **kw):
    """Write the figure as PNG under explanations_png/, never the SVG."""
    path = os.path.abspath(str(fname))
    rel = os.path.relpath(path, SRC)
    assert not rel.startswith(".."), f"figure outside explanations/: {path}"
    out = os.path.join(DST, os.path.splitext(rel)[0] + ".png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    kw.pop("format", None)
    kw["dpi"] = DPI
    _orig_savefig(self, out, *args, format="png", **kw)
    written.append(out)


def run(script, *args):
    """Run one generator as if from the command line."""
    path = os.path.join(SRC, script)
    assert os.path.exists(path), path
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.argv = [path] + list(args)
    sys.path.insert(0, os.path.dirname(path))
    try:
        runpy.run_path(path, run_name="__main__")
    finally:
        sys.argv, sys.path = saved_argv, saved_path


def svg_size(path):
    """Width and height in px from an SVG's root element."""
    import re
    head = open(path).read(4096)
    m = re.search(r'<svg[^>]*\bwidth="([\d.]+)(?:px)?"[^>]*\bheight="'
                  r'([\d.]+)(?:px)?"', head)
    assert m, f"no width/height on <svg>: {path}"
    return round(float(m.group(1))), round(float(m.group(2)))


def rasterize(svg, png):
    """SVG -> PNG at STEP_SCALE with headless Chrome."""
    assert CHROME, "need google-chrome or chromium to rasterize SVG"
    w, h = svg_size(svg)
    os.makedirs(os.path.dirname(png), exist_ok=True)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
                    "--hide-scrollbars", f"--window-size={w},{h}",
                    f"--force-device-scale-factor={STEP_SCALE}",
                    f"--screenshot={png}", "file://" + svg],
                   check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=120)
    assert os.path.getsize(png) > 0, png
    written.append(png)


def main():
    exp_root = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(ROOT, "Benchmark", "afm_experiments")
    configs = sys.argv[2] if len(sys.argv) > 2 else "repl,thr6,thr8"
    graphs = os.path.join(SRC, "graphs")
    Figure.savefig = _png_savefig
    try:
        run("graphs/scripts/gen_motivation_graphs.py", exp_root, graphs)
        for s in ("gen_results_graphs.py", "gen_metric_graphs.py",
                  "gen_insight_graphs.py"):
            run(f"graphs/scripts/{s}", exp_root, configs, graphs)
        for s in ("gen_sweep_graphs.py", "gen_motivation_sharing.py",
                  "gen_coherence_graphs.py"):
            run(f"graphs/scripts/{s}", exp_root, graphs)
        for s in ("gen_partition_diagram.py", "gen_a100_architecture.py",
                  "gen_directory_entry.py", "gen_replica_cost_timeline.py",
                  "gen_gpu_basics.py"):
            run(f"diagrams/scripts/{s}")
    finally:
        Figure.savefig = _orig_savefig
    # Animations: step SVGs and GIFs as the animation scripts last wrote them.
    for sub in ("replication", "remote_read"):
        d = os.path.join(SRC, "diagrams", sub)
        for f in sorted(os.listdir(d)):
            src = os.path.join(d, f)
            dst = os.path.join(DST, "diagrams", sub, f)
            if "_step_" in f and f.endswith(".svg"):
                rasterize(src, dst[:-4] + ".png")
            elif f.endswith(".gif"):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                written.append(dst)
    print(f"{len(written)} files in {os.path.relpath(DST, ROOT)}/")


if __name__ == "__main__":
    main()
