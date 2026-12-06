"""Benchmark suites shared by the graph scripts: where each suite's runs are,
which benchmarks count, and how they are labelled and coloured.

Runs live in <exp_root>/<runs dir>/<config>/<bench>/out.log (see
Benchmark/afm_experiments/CONFIGS.md). To add a benchmark from a new suite,
run it into runs_extra/ and give it a LABEL and an EXTRA_TAG entry here.
"""
import os

VIOLET, MAGENTA, YELLOW = "#6a4ce2", "#e24d8b", "#f2a600"

# Suite name -> (runs dir under exp_root, legend text, colour). Colours avoid
# the configuration colours (gray, blue, aqua, orange, red) and green, which
# means "served by the replica".
SUITES = {
    "PolyBench": ("runs", "PolyBench/GPU", VIOLET),
    "Rodinia": ("runs_rodinia", "Rodinia", MAGENTA),
    "Other": ("runs_extra", "Rodinia 3.1, Parboil, Pannotia", YELLOW),
}
# PolyBench kernels that use both partitions (atax, mvt, covariance and
# correlation launch 2-16 thread blocks, all on partition 0, and were not
# simulated to completion). Rodinia and Other: every benchmark run under afm.
POLYBENCH = ["2mm", "3mm", "gemm", "syrk", "syr2k", "2DConvolution",
             "3DConvolution", "fdtd2d"]
LABEL = {"2mm": "2MM", "3mm": "3MM", "gemm": "GEMM", "syrk": "SYRK",
         "syr2k": "SYR2K", "2DConvolution": "2DConv",
         "3DConvolution": "3DConv", "fdtd2d": "FDTD-2D",
         "b+tree": "B+Tree", "spmv": "SpMV", "sgemm": "SGEMM",
         "pagerank_spmv": "PageRank"}
# Short suite tag after a benchmark's name, e.g. "GEMM (PB)".
TAG = {"PolyBench": "PB", "Rodinia": "Rod"}
EXTRA_TAG = {"b+tree": "Rod 3.1", "spmv": "Parboil", "sgemm": "Parboil",
             "pagerank_spmv": "Pannotia"}
# Explains the tags, for chart notes.
TAG_NOTE = ("PB = PolyBench/GPU, Rod = Rodinia 2.0, Rod 3.1 = Rodinia 3.1, "
            "Parboil, Pannotia.")


def root(exp_root, suite, config=None):
    d = os.path.join(exp_root, SUITES[suite][0])
    return os.path.join(d, config) if config else d


def benchmarks(exp_root, suite):
    """Benchmarks of a suite (Rodinia/Other: those run under afm)."""
    if suite == "PolyBench":
        return list(POLYBENCH)
    d = root(exp_root, suite, "afm")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def suite_list(exp_root):
    """Suites that have runs, in display order."""
    return [s for s in SUITES if benchmarks(exp_root, s)]


def tag(suite, bench):
    return EXTRA_TAG[bench] if suite == "Other" else TAG[suite]


def label(bench):
    return LABEL.get(bench, bench)


def name(suite, bench):
    """Display name with suite tag, e.g. "SpMV (Parboil)"."""
    return f"{label(bench)} ({tag(suite, bench)})"


def color(suite):
    return SUITES[suite][2]


def legend_text(suite):
    return SUITES[suite][1]
