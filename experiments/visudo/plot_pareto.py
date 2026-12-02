"""Plot log-MC error vs cumulative compilation time, with a Pareto frontier.

Loads the per-round tracker JSON files written by mc_apricot / mc_sddaco, then treats every
(tracker, round) pair as a candidate point:
  x = cumulative compilation time up to and including that round
  y = |log10(global_fuzzy_mc) - log10(MC_GROUNDTRUTH)|   (linear y-axis)

Pools candidates across all runs and methods, computes the Pareto frontier
(minimize x and y), and plots all candidates (faded) plus the frontier
(highlighted) with per-point annotations describing method, rmax config,
round phase (# exact / # method rounds completed), and factors remaining.

Usage
-----
1. Plot every frontier point (default, useful for exploration):

       python experiments/visudo/plot_pareto.py --N 9

2. List the frontier with positional IDs (#0, #1, …) and stable selectors,
   so you can pick a few representatives to label:

       python experiments/visudo/plot_pareto.py --N 9 --list-frontier

3. Paste the IDs you want into LABEL_SELECTION near the top of this file,
   each mapped to a (dx, dy) offset in points. Re-run without
   --list-frontier: only those points get labeled, each connected to its
   marker by a dotted arrow. Tweak offsets until the layout reads well:

       LABEL_SELECTION = {
           "#0":  (60, -20),
           "#5":  (-40, 80),
           "apricot:HTTRound:nif=113:r_init=30:r_e=500:r=500:rd=4": (-30, 120),
       }

   Empty LABEL_SELECTION means "label everything" (mode 1).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os

import matplotlib

# Use the PGF backend so xcolor renders correctly in the output PDF.
# PGF pipes the figure through pdflatex directly, preserving inline color.
matplotlib.use("pgf")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, TextArea  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Render text via LaTeX (with xcolor). Required for the colored tag diagrams.
USE_TEX: bool = True
OUTPUT_FORMAT: str = "pdf"  # "pdf", "ps", or "png"

_LATEX_PREAMBLE = "\n".join(
    [
        # Scalable fonts. Without lmodern, the default Computer Modern bitmap
        # fonts only come in a fixed set of sizes (max 24.88pt) and LaTeX
        # silently substitutes the nearest one — so any fontsize above ~25pt
        # renders at the same size as ~25pt.
        r"\usepackage{lmodern}",
        r"\usepackage{xcolor}",
        r"\usepackage{amsmath}",
        r"\newcommand{\KC}{\text{KC}}",
    ]
)

if USE_TEX:
    # NOTE: do NOT set text.usetex=True with the PGF backend. PGF already
    # routes everything through pdflatex; setting text.usetex on top of it
    # makes PGF lock every emitted \fontsize{...} to the rcParams default
    # (10pt), so per-Text fontsize kwargs are silently ignored.
    plt.rcParams["pgf.texsystem"] = "pdflatex"
    plt.rcParams["pgf.rcfonts"] = False
    plt.rcParams["pgf.preamble"] = _LATEX_PREAMBLE

# Arrow glyph between header fragments — needs math mode under usetex.
ARROW_TXT: str = r" $\rightarrow$ " if USE_TEX else " → "


# Total problem size N for the leading position in the LaTeX diagram tags.
N_TOTAL_BY_N: dict[int, int] = {9: 810, 6: 216, 4: 56}

# Colors for label fragments.
COLOR_INITIAL = "teal"  # initial factor approximation
COLOR_FUZZY = "magenta"  # fuzzy multiplications
COLOR_EXACT = "darkorange"  # exact multiplications
COLOR_METHOD = "darkviolet"  # operator approximation

# Default color/marker for candidate points without any method multiplication
# (fuzzy baseline, or method runs whose plotted round hasn't reached any
# method-mult yet). Method runs only get their per-method styling once
# n_method_mults > 0, so e.g. an early TCI round looks identical to a fuzzy
# point — the visual distinction tracks "did we actually do TCI yet".
POINT_COLOR = "steelblue"

# Per-method (color, marker) used only when n_method_mults > 0.
METHOD_COLOR: dict[str, str] = {
    "HaTT": "darkviolet",
    "HTTRound": "darkviolet",
    "TCI": "forestgreen",
    "RSI": "forestgreen",
}
METHOD_MARKER: dict[str, str] = {
    "HaTT": "D",
    "HTTRound": "o",
    "TCI": "o",
    "RSI": "D",
}
# Color for SDD+Fuzzy points loaded from sddaco_trackers/.
COLOR_SDDACO = "gold"

# If True, also load points from sddaco_trackers/N{N}/*.json and plot them in
# COLOR_SDDACO with a simpler annotation (no rmax / rank values).
INCLUDE_SDDACO: bool = True

# If True, drop every APRICOT candidate whose rmax_exact or rmax is 1000 (keeping
# only the rank-500 runs) and omit the rank-below-arrow on the MUL and RMUL
# arrows in the labels — since every remaining run shares rank 500, the label
# becomes redundant. The SVD arrow's r_init is still shown as a subscript.
SKIP_RANK_1000: bool = True

# Offset (in points) applied to every Pareto annotation. Negative x/y push the
# label down-left from the marker.
LABEL_OFFSET: tuple[float, float] = (-15, -35)

# Drop candidates whose MC estimate falls below this floor (also excludes
# negatives). Set to 0 to keep all positive values.
MC_MIN_EPS: float = 0

# Drop candidates whose MC estimate exceeds this ceiling (per-N override).
# Falls back to MC_MAX_DEFAULT for any N not listed.
MC_MAX_DEFAULT: float = 1e100
MC_MAX_BY_N: dict[int, float] = {4: 10e4, 6: 10e100}

# Override rmax_init for specific (sudoku_N, n_initial_factors) pairs. Keys
# match candidates whose tracker reports those values; the override replaces
# the value used in labels.
RMAX_INIT_OVERRIDE: dict[tuple[int, int], int] = {
    (9, 810): 9,
    (6, 216): 6,
    (4, 56): 4,
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--N", type=int, required=True, help="Sudoku size (e.g. 4, 6, 9)")
parser.add_argument(
    "--list-frontier",
    action="store_true",
    help=(
        "Print each Pareto frontier point with a positional index (#N) and a "
        "stable selector, then exit. Use the printed IDs to populate "
        "LABEL_SELECTION at the top of this script."
    ),
)
parser.add_argument(
    "--no-ylabel",
    action="store_true",
    help="Skip rendering the y-axis label.",
)
args = parser.parse_args()


# ---- Manual label selection / placement ---------------------------------
# Maps a selector to (dx, dy) offset in points for the label box.
# Selector is either a positional index (e.g. "#3") or the long stable form
# printed by --list-frontier (e.g. "apricot:HTTRound:nif=750:r_init=30:r_e=30:
# r=500:rd=22"). If LABEL_SELECTION is empty, every frontier point gets a
# label at the default offset (LABEL_OFFSET); otherwise only the points whose
# #-index OR full selector is a key of this dict are labeled, each at the
# specified offset, and connected to the data point with a dotted arrow.
# Tuned label placements per Sudoku N. The actual LABEL_SELECTION used at
# runtime is picked from this dict via args.N (empty dict → no manual labels,
# i.e. fall back to "label every frontier point").
LABEL_SELECTION_BY_N: dict[int, dict[str, tuple[float, float]]] = {
    9: {
        "#0": (50, -10),
        # "#1": (50, -140),
        # "#1": (60, 50),
        "#5": (40, 30),
        "#8": (20, 20),
        # "#11": (60, 140),
        "#13": (10, 20),
    },
    6: {
        "#0": (40, -4),
        "#7": (40, 10),
        "#12": (30, 20),
        # "#14": (40, 10),
        "#19": (0, 30),
    },
    4: {"#0": (20, -20), "#9": (20, 20)},
}
LABEL_SELECTION: dict[str, tuple[float, float]] = LABEL_SELECTION_BY_N.get(args.N, {})

# ---- Always-on highlight boxes ------------------------------------------
# Two extra annotations that are not driven by LABEL_SELECTION:
#   * CTSketch  : the fuzzy initial-round point with the largest
#                 n_initial_factors. Drawn with a small-caps "(CTSketch)"
#                 caption above a dotted box.
#   * SDD-best  : the SDDACO candidate that compiled the most factors
#                 (max n_exact_mults). Drawn as an unnamed dotted box.
# Each can be toggled and repositioned independently.
SHOW_CTSKETCH_BOX: bool = True
SHOW_SDD_BEST_BOX: bool = False

# N=4 only: highlight the blue (exact-only) point with the lowest error,
# i.e. a candidate plotted in POINT_COLOR (n_method_mults == 0, not SDDACO)
# whose n_exact_mults > 0 and y is minimal among those.
SHOW_EXACT_ONLY_BEST_BOX: bool = args.N == 4

# Per-N offsets (in points) for the highlight boxes.
CTSKETCH_BOX_OFFSET_BY_N: dict[int, tuple[float, float]] = {
    9: (20, 20),
    6: (20, 20),
    4: (40, -10),
}
SDD_BEST_BOX_OFFSET_BY_N: dict[int, tuple[float, float]] = {
    9: (150, 20),
    6: (10, 10),
    4: (20, 0),
}
EXACT_ONLY_BEST_BOX_OFFSET_BY_N: dict[int, tuple[float, float]] = {
    4: (40, -20),
}
CTSKETCH_BOX_OFFSET: tuple[float, float] = CTSKETCH_BOX_OFFSET_BY_N.get(args.N, (80, 90))
SDD_BEST_BOX_OFFSET: tuple[float, float] = SDD_BEST_BOX_OFFSET_BY_N.get(args.N, (20, 0))
EXACT_ONLY_BEST_BOX_OFFSET: tuple[float, float] = EXACT_ONLY_BEST_BOX_OFFSET_BY_N.get(
    args.N, (40, -20)
)

# ---- Low-AP cluster highlight (N=9 only) --------------------------------
# Dashed rectangle drawn around the bottom-right cluster of low-AP points,
# with a "Low AP" text label connected by an arrow. All coordinates are in
# DATA units: x = compilation time (s), on the log x-axis; y = |log10 MC -
# log10 GT|, on the broken-axis BOTTOM panel for N=9. Read values directly
# off the rendered figure to tune.
SHOW_LOW_AP_BOX: bool = args.N == 9

# Box extents: (x_left, x_right, y_bottom, y_top) in data coords.
LOW_AP_BOX_XYXY: tuple[float, float, float, float] = (1000.0, 5000.0, 4.5, 5.5)

# "Low AP" text anchor in data coords (placed wherever you want the label).
LOW_AP_TEXT_XY: tuple[float, float] = (90.0, 5.0)

# Point on/near the rectangle the arrow tip lands at (data coords).
# Default targets the rectangle's top-left corner.
LOW_AP_ARROW_TARGET_XY: tuple[float, float] = (900.0, 5)


def selector_for(c: dict) -> str:
    """Stable, human-readable identifier for a candidate point."""
    if c.get("source") == "sddaco":
        return f"sddaco:nif={c.get('n_init')}:rd={c['round_idx']}"
    return (
        f"apricot:{c['method']}"
        f":nif={c['n_initial_factors']}"
        f":r_init={c['rmax_init']}"
        f":r_e={c['rmax_exact']}"
        f":r={c['rmax']}"
        f":rd={c['round_idx']}"
    )


def final_factors_for(c: dict):
    """Number of factors remaining after this candidate's round (the magenta K in labels)."""
    if c.get("source") == "sddaco":
        return c.get("n_remaining", "?")
    n_remaining = c.get("n_factors_out")
    if c.get("method") != "fuzzy" and isinstance(n_remaining, (int, float)):
        return math.ceil(n_remaining / 2)
    return n_remaining if n_remaining is not None else "?"


# ---- Configure tracker paths here ----
TRACKER_PATTERNS = [
    f"mult_trackers/N{args.N}/*.json",  # written by experiments.visudo.mc_apricot
]

OUTPUT_DIR = "experiments/visudo/plot_pareto"
OUTPUT_FILENAME = f"pareto_mc_delta_vs_time_N{args.N}.{OUTPUT_FORMAT}"

# Ground-truth target for the fuzzy MC estimate, by N.
MC_GROUNDTRUTH_BY_N: dict[int, float] = {4: 288, 6: 28200960, 9: 6.67e21}
assert args.N in MC_GROUNDTRUTH_BY_N, (
    f"No MC_GROUNDTRUTH configured for N={args.N}; known: {sorted(MC_GROUNDTRUTH_BY_N)}"
)
MC_GROUNDTRUTH: float = MC_GROUNDTRUTH_BY_N[args.N]
MC_MAX: float = MC_MAX_BY_N.get(args.N, MC_MAX_DEFAULT)

# ---- Figure size (target: NeurIPS half-textwidth) ----------------------
# NeurIPS textwidth is ~5.5"; half is ~2.75". Aspect kept close to the
# original 14:9 layout. Include in the paper without a `width=` override:
#     \includegraphics{pareto_mc_delta_vs_time_N9.pdf}
# so no rescaling happens and the in-figure font sizes match the document.
FIGSIZE: tuple[float, float] = (3, 2.25)

# ---- Font sizes (tune for the paper) -----------------------------------
# NeurIPS body font is 10pt; we cap labels at ~80% (8pt) and ticks slightly
# smaller. With the lmodern preamble, these are honored at exact sizes.
LABEL_FONTSIZE: int = 8
AXIS_LABEL_FONTSIZE: int = 8
TICK_FONTSIZE: int = 6

# ---- Marker sizes (matplotlib `s=` units, area in pt^2) ---------------
# Scaled down ~25× from the original (14×9 in) layout.
MARKER_SIZE_OFF_FRONTIER: int = 6
MARKER_SIZE_FRONTIER: int = 22
MARKER_SIZE_FRONTIER_DIM: int = 10

_LABEL_FONTSIZE = LABEL_FONTSIZE
_LABEL_PAD = 0.3
_LABEL_OFFSET = LABEL_OFFSET

# Y-axis configuration. If BROKEN_AXIS is True, the y-axis is split into two
# linear stacked panels with the empty range (AXIS_BREAK_LOW, AXIS_BREAK_HIGH)
# hidden by a diagonal break mark. If False, the axis uses a single panel,
# linear or log depending on Y_LOG_SCALE.
# Per-N broken-axis ranges. If args.N is in this dict the y-axis is split into
# two linear stacked panels and the (low, high) range is hidden by a diagonal
# break mark; otherwise the plot uses a single panel (linear or log per
# Y_LOG_SCALE below).
AXIS_BREAK_BY_N: dict[int, tuple[float, float]] = {
    9: (15.0, 150.0),
    6: (4.0, 15.0),
}
_axis_break = AXIS_BREAK_BY_N.get(args.N)
BROKEN_AXIS: bool = _axis_break is not None
AXIS_BREAK_LOW: float = _axis_break[0] if _axis_break else 0.0
AXIS_BREAK_HIGH: float = _axis_break[1] if _axis_break else 0.0
# Size of the visual gap between panels, per N (only used if BROKEN_AXIS).
# Falls back to BROKEN_GAP_DEFAULT when args.N is missing.
BROKEN_GAP_DEFAULT: float = 0.5
BROKEN_GAP_BY_N: dict[int, float] = {
    9: 0.5,
    6: 0.25,
    4: 0.5,
}
BROKEN_GAP: float = BROKEN_GAP_BY_N.get(args.N, BROKEN_GAP_DEFAULT)
# Vertical share of the figure given to the upper (high-y) panel, per N.
# Falls back to BROKEN_AXIS_TOP_RATIO_DEFAULT when args.N is missing.
BROKEN_AXIS_TOP_RATIO_DEFAULT: float = 0.25
BROKEN_AXIS_TOP_RATIO_BY_N: dict[int, float] = {
    9: 0.25,
    6: 0.35,
    4: 0.25,
}
BROKEN_AXIS_TOP_RATIO: float = BROKEN_AXIS_TOP_RATIO_BY_N.get(args.N, BROKEN_AXIS_TOP_RATIO_DEFAULT)
Y_LOG_SCALE: bool = True  # only used when BROKEN_AXIS is False

# If True, plot all non-frontier candidates faded for context.
SHOW_ALL_CANDIDATES: bool = True

# If True, annotate each Pareto frontier point with its metadata.
ANNOTATE_FRONTIER: bool = True

# If not None, only frontier points with global_ap strictly greater
# than this threshold get the full highlight treatment (large marker, black
# edge, annotation). Below-threshold frontier points are drawn dimmer and
# unlabeled so the frontier line still reads.
AP_HIGHLIGHT_THRESHOLD: float | None = 0.95  # e.g. 0.95 to filter by AP

# If True, drop low-AP points entirely (not even faded) before frontier
# computation. The candidate-marker legend entry is also hidden, since every
# visible point passes the threshold.
HIDE_LOW_AP: bool = False


def load_tracker(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


tracker_paths = sorted(set(p for pat in TRACKER_PATTERNS for p in glob.glob(pat)))
assert tracker_paths, f"No tracker files found for patterns: {TRACKER_PATTERNS}"
print(f"Found {len(tracker_paths)} tracker file(s)")

all_trackers = [(p, load_tracker(p)) for p in tracker_paths]
all_trackers = [
    (p, t) for p, t in all_trackers if not t["hyperparameters"].get("orthogonalize", False)
]

# Deduplicate fuzzy runs: group by (n_initial_factors, seed, rmax_init) and keep
# one representative. The initial round depends only on these; other fields like
# rmax_exact, ntries, rmax don't affect the fuzzy baseline.
_fuzzy_dedup_keys = ("n_initial_factors", "seed", "rmax_init")
_seen_fuzzy_keys: set = set()
_deduped: list = []
for p, t in all_trackers:
    hp = t["hyperparameters"]
    if hp.get("method") == "fuzzy":
        key = tuple(hp.get(k) for k in _fuzzy_dedup_keys)
        if key in _seen_fuzzy_keys:
            continue
        _seen_fuzzy_keys.add(key)
    _deduped.append((p, t))
print(f"After fuzzy dedupe: {len(_deduped)} / {len(all_trackers)} trackers")
all_trackers = _deduped

# ---- Derive cumulative compilation time per round ----
for _, tracker in all_trackers:
    cumulative = 0.0
    for r in tracker.get("rounds", []):
        rct = r.get("round_compilation_time")
        if rct is not None:
            cumulative += rct
        r["cumulative_compilation_time"] = cumulative


def count_phase_up_to(tracker: dict, round_idx: int) -> tuple[int, int, int]:
    """(n_initial, n_exact, n_method) rounds completed up to and including round_idx."""
    ni = ne = nm = 0
    for i, r in enumerate(tracker["rounds"]):
        if i > round_idx:
            break
        rt = r.get("round_type", "method")
        if rt == "initial":
            ni += 1
        elif rt == "exact":
            ne += 1
        else:
            nm += 1
    return ni, ne, nm


def count_mults_up_to(tracker: dict, round_idx: int) -> tuple[int, int]:
    """(exact_mults, method_mults) up to and including round_idx.

    Inferred from factor counts: each round reduces the factor count by the
    number of multiplications it performed (factors_in - factors_out).
    """
    em = mm = 0
    for i, r in enumerate(tracker["rounds"]):
        if i > round_idx:
            break
        f_in = r.get("n_factors_in") or 0
        f_out = r.get("n_factors_out") or 0
        d = max(0, f_in - f_out)
        rt = r.get("round_type", "method")
        if rt == "exact":
            em += d
        elif rt != "initial":
            mm += d
    return em, mm


# ---- Collect candidate points ----
candidates: list[dict] = []
for path, tracker in all_trackers:
    hp = tracker["hyperparameters"]
    method = hp["method"]
    n_initial_factors = hp.get("n_initial_factors")
    rmax_init = RMAX_INIT_OVERRIDE.get((args.N, n_initial_factors), hp.get("rmax_init", "?"))
    rmax_exact = hp.get("rmax_exact", "?")
    rmax = hp.get("rmax", "-") if method != "fuzzy" else "-"
    double_prec = bool(hp.get("double_precision", False))
    rounds = tracker.get("rounds", [])
    n_factors_in = rounds[0].get("n_factors_in", "?") if rounds else "?"
    for i, r in enumerate(rounds):
        mc = r.get("global_fuzzy_mc")
        t_cum = r.get("cumulative_compilation_time")
        if mc is None or t_cum is None:
            continue
        if mc < MC_MIN_EPS or mc > MC_MAX:
            continue
        if mc <= 0:
            continue
        delta = abs(mc - MC_GROUNDTRUTH)
        log_delta = abs(math.log10(mc) - math.log10(MC_GROUNDTRUTH))
        _, ne, nm = count_phase_up_to(tracker, i)
        em, mm = count_mults_up_to(tracker, i)
        # Non-fuzzy methods implicitly halve the fuzzy factors (the "/2"
        # tag); fold those exact multiplications into em.
        if method != "fuzzy":
            em += (r.get("n_factors_out") or 0) // 2
        candidates.append(
            {
                "x": t_cum,
                "y": log_delta,
                "delta": delta,
                "log_delta": log_delta,
                "source": "apricot",
                "method": method,
                "rmax_init": rmax_init,
                "rmax_exact": rmax_exact,
                "rmax": rmax,
                "double_precision": double_prec,
                "n_exact": ne,
                "n_method": nm,
                "n_exact_mults": em,
                "n_method_mults": mm,
                "n_factors_in": n_factors_in,
                "n_factors_out": r.get("n_factors_out", "?"),
                "n_initial_factors": n_initial_factors,
                "global_ap": r.get("global_ap"),
                "round_idx": i,
                "seed": hp.get("seed"),
                "path": path,
            }
        )

print(f"Collected {len(candidates)} APRICOT candidate points")
assert candidates, "No candidate points with both global_fuzzy_mc and compilation time"

if INCLUDE_SDDACO:
    sddaco_paths = sorted(glob.glob(f"sddaco_trackers/N{args.N}/*.json"))
    print(f"Found {len(sddaco_paths)} SDDACO tracker file(s)")
    n_sddaco_before = len(candidates)
    for path in sddaco_paths:
        with open(path) as f:
            tracker = json.load(f)
        rounds = tracker.get("rounds", [])
        if not rounds:
            continue
        n_init = rounds[0].get("remaining_factors")
        sdd_seed = tracker.get("hyperparameters", {}).get("seed")
        for r in rounds:
            mc = r.get("mc_estimate")
            t_cum = r.get("cumulative_time_s")
            if mc is None or t_cum is None:
                continue
            if mc < MC_MIN_EPS or mc > MC_MAX:
                continue
            if mc <= 0:
                continue
            delta = abs(mc - MC_GROUNDTRUTH)
            log_delta = abs(math.log10(mc) - math.log10(MC_GROUNDTRUTH))
            n_rem = r.get("remaining_factors") or 0
            candidates.append(
                {
                    "x": t_cum,
                    "y": log_delta,
                    "delta": delta,
                    "log_delta": log_delta,
                    "source": "sddaco",
                    "n_init": n_init,
                    "n_remaining": n_rem,
                    "n_exact_mults": max(0, (n_init or 0) - n_rem),
                    "global_ap": None,
                    "method": "sddaco",
                    "round_idx": r.get("round", 0),
                    "seed": sdd_seed,
                    "path": path,
                }
            )
    print(f"Collected {len(candidates) - n_sddaco_before} SDDACO candidate points")

if HIDE_LOW_AP and AP_HIGHLIGHT_THRESHOLD is not None:
    n_before = len(candidates)
    candidates = [
        c
        for c in candidates
        if c.get("source") == "sddaco"
        or (c.get("global_ap") is not None and c["global_ap"] > AP_HIGHLIGHT_THRESHOLD)
    ]
    print(f"After AP > {AP_HIGHLIGHT_THRESHOLD} filter: {len(candidates)} / {n_before}")
    assert candidates, f"No candidates left after AP > {AP_HIGHLIGHT_THRESHOLD} filter"

if SKIP_RANK_1000:
    n_before = len(candidates)
    candidates = [
        c
        for c in candidates
        if c.get("source") == "sddaco" or (c.get("rmax_exact") != 1000 and c.get("rmax") != 1000)
    ]
    print(f"After SKIP_RANK_1000 filter: {len(candidates)} / {n_before}")
    assert candidates, "No candidates left after SKIP_RANK_1000 filter"


def pareto_frontier(points: list[dict]) -> list[int]:
    """Indices of points on the Pareto frontier (minimize x and |log mc - log GT|)."""
    order = sorted(range(len(points)), key=lambda i: (points[i]["x"], points[i]["log_delta"]))
    frontier: list[int] = []
    best = float("inf")
    for i in order:
        if points[i]["log_delta"] < best - 1e-30:
            frontier.append(i)
            best = points[i]["log_delta"]
    return frontier


frontier_idx = pareto_frontier(candidates)
print(f"Pareto frontier has {len(frontier_idx)} point(s)")


# ---- Plot ----
methods = sorted({c["method"] for c in candidates})

if BROKEN_AXIS:
    fig = plt.figure(figsize=FIGSIZE)
    _gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[BROKEN_AXIS_TOP_RATIO, 1.0 - BROKEN_AXIS_TOP_RATIO],
        hspace=BROKEN_GAP,
    )
    ax_top = fig.add_subplot(_gs[0])
    ax_bot = fig.add_subplot(_gs[1], sharex=ax_top)
    ax = ax_bot  # default "ax" for code paths that need a single axis
    _AXES = (ax_top, ax_bot)
else:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    # In the single-axis case both names point to the same Axes so
    # `_axis_for` and the broken-axis-only blocks remain valid.
    ax_top = ax
    ax_bot = ax
    _AXES = (ax,)


def _axis_for(y_value):
    """Pick the axis whose ylim covers `y_value` (broken-axis aware)."""
    if BROKEN_AXIS and y_value is not None and y_value >= AXIS_BREAK_HIGH:
        return ax_top
    return ax_bot


def _color_for(c: dict) -> str:
    if c.get("source") == "sddaco":
        return COLOR_SDDACO
    if c.get("n_method_mults", 0) > 0:
        return METHOD_COLOR.get(c.get("method", ""), POINT_COLOR)
    return POINT_COLOR


def _marker_for(c: dict) -> str:
    if c.get("source") == "sddaco":
        return "o"
    if c.get("n_method_mults", 0) > 0:
        return METHOD_MARKER.get(c.get("method", ""), "o")
    return "o"


def _darken(color, factor: float = 0.55):
    r, g, b = matplotlib.colors.to_rgb(color)
    return (r * factor, g * factor, b * factor)


if SHOW_ALL_CANDIDATES:
    _style_groups: dict[tuple[str, str], list[dict]] = {}
    for c in candidates:
        _style_groups.setdefault((_color_for(c), _marker_for(c)), []).append(c)
    for (color, marker), pts in _style_groups.items():
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        for _a in _AXES:
            _a.scatter(
                xs,
                ys,
                color=color,
                marker=marker,
                alpha=0.2,
                s=MARKER_SIZE_OFF_FRONTIER,
                zorder=2,
            )

# Frontier: sorted by x for the connecting line.
frontier_sorted = sorted(frontier_idx, key=lambda i: candidates[i]["x"])
fx = [candidates[i]["x"] for i in frontier_sorted]
fy = [candidates[i]["y"] for i in frontier_sorted]
_LINE_KW = dict(color="black", linestyle="--", alpha=0.51, linewidth=0.8, zorder=4)
if BROKEN_AXIS:
    # Plot each panel's line using only the points whose y is in that panel's
    # range. The cross-gap segment is dropped on both panels, producing a
    # clean visual break in the Pareto line at the broken-axis gap.
    _fx_top = [x for x, y in zip(fx, fy) if y >= AXIS_BREAK_HIGH]
    _fy_top = [y for y in fy if y >= AXIS_BREAK_HIGH]
    _fx_bot = [x for x, y in zip(fx, fy) if y < AXIS_BREAK_HIGH]
    _fy_bot = [y for y in fy if y < AXIS_BREAK_HIGH]
    if _fx_top:
        ax_top.plot(_fx_top, _fy_top, **_LINE_KW)
    if _fx_bot:
        ax_bot.plot(_fx_bot, _fy_bot, **_LINE_KW)
else:
    ax.plot(fx, fy, **_LINE_KW)


def passes_ap(c: dict) -> bool:
    if c.get("source") == "sddaco":
        return True
    if AP_HIGHLIGHT_THRESHOLD is None:
        return True
    ap = c.get("global_ap")
    return ap is not None and ap > AP_HIGHLIGHT_THRESHOLD


# Frontier points: fully highlighted if they pass the AP filter, dimmed otherwise
for i in frontier_sorted:
    c = candidates[i]
    color = _color_for(c)
    marker = _marker_for(c)
    target_ax = _axis_for(c["y"])
    if passes_ap(c):
        target_ax.scatter(
            c["x"],
            c["y"],
            color=color,
            marker=marker,
            s=MARKER_SIZE_FRONTIER,
            edgecolors=_darken(color),
            linewidths=1.4,
            zorder=6,
        )
    else:
        target_ax.scatter(
            c["x"],
            c["y"],
            color=color,
            marker=marker,
            s=MARKER_SIZE_FRONTIER_DIM,
            alpha=0.35,
            edgecolors="none",
            zorder=5,
        )


def _apricot_label_latex(c: dict, n_total: int) -> str:
    """LaTeX math string for a APRICOT point.

    Layout:
        N -[#PREMUL]-> -[TT-SVD,(R_init)]-> -[#MUL,(R)]-> -[#RMUL method,(R)]-> K
    Arrows whose multiplication count is zero are omitted.
    """
    n_initial = c.get("n_initial_factors") or 0
    n_premul = max(0, n_total - n_initial)

    n_remaining = c["n_factors_out"]
    method = c["method"]
    if method != "fuzzy" and isinstance(n_remaining, (int, float)):
        n_remaining = math.ceil(n_remaining / 2)
    k = n_remaining if n_remaining is not None else "?"

    parts: list[str] = [str(n_total)]

    if n_premul > 0:
        parts.append(r"\textcolor{orange}{\overset{\text{" + f"{n_premul}x" + r"}}{\to}}")

    # SVD arrow: rank rendered in parentheses next to SVD (e.g. SVD(9))
    # rather than as a subscript or below the arrow.
    parts.append(r"\textcolor{teal}{\overset{R\!=\!" + str(c["rmax_init"]) + r"}{\to}}")

    n_exact_mults = c.get("n_exact_mults", 0)
    if n_exact_mults > 0:
        if SKIP_RANK_1000:
            parts.append(r"\textcolor{orange}{\overset{\text{" + f"{n_exact_mults}x" + r"}}{\to}}")
        else:
            parts.append(
                r"\textcolor{orange}{\underset{\text{ ("
                + str(c["rmax_exact"])
                + r")}}{\overset{\text{"
                + f"{n_exact_mults}x"
                + r"}}{\to}}}"
            )

    n_method_mults = c.get("n_method_mults", 0)
    if n_method_mults > 0:
        if SKIP_RANK_1000:
            parts.append(r"\textcolor{violet}{\overset{\text{" + f"{n_method_mults}x" + r"}}{\to}}")
        else:
            parts.append(
                r"\textcolor{violet}{\underset{\text{ ("
                + str(c["rmax"])
                + r")}}{\overset{\text{"
                + f"{n_method_mults}x"
                + r"}}{\to}}}"
            )

    parts.append(r"\textcolor{magenta}{" + str(k) + r"}")
    return "$" + r"".join(parts) + "$"


def _sdd_label_latex(c: dict) -> str:
    """LaTeX math string for an SDD+Fuzzy point.

    Layout: N -[KC]-> -[#MUL]-> K
    """
    n_init = c.get("n_init")
    n_init_str = str(n_init) if n_init is not None else "?"
    n_remaining = c.get("n_remaining", "?")
    n_exact_mults = c.get("n_exact_mults", 0)

    parts: list[str] = [n_init_str]
    parts.append(r"\textcolor[HTML]{FFBE2A}{\overset{\KC}{\to}}")
    if n_exact_mults > 0:
        parts.append(r"\textcolor{orange}{\overset{\text{" + f"{n_exact_mults}x" + r"}}{\to}}")
    parts.append(r"\textcolor{magenta}{" + str(n_remaining) + r"}")
    return "$" + r"\,".join(parts) + "$"


def build_pareto_label_box(c: dict):
    n_total = N_TOTAL_BY_N.get(args.N)
    assert n_total is not None, f"No N_TOTAL_BY_N entry for N={args.N}"
    if c.get("source") == "sddaco":
        latex = _sdd_label_latex(c)
    else:
        latex = _apricot_label_latex(c, n_total)
    return TextArea(latex, textprops=dict(color="black", size=_LABEL_FONTSIZE))


# Build the ordered list of frontier candidates that pass the AP filter; their
# position in this list defines the "#N" positional selector.
labelable_frontier: list[dict] = [
    c for c in (candidates[i] for i in frontier_sorted) if passes_ap(c)
]

if args.list_frontier:
    print("# Pareto frontier (sorted by x). Copy any of these into LABEL_SELECTION:")
    for pos, c in enumerate(labelable_frontier):
        sel = selector_for(c)
        seed = c.get("seed")
        seed_str = f"seed={seed}" if seed is not None else "seed=?"
        if c.get("source") == "sddaco":
            n_final = c.get("n_remaining", "?")
        else:
            n_final = c.get("n_factors_out", "?")
        print(f"  #{pos:<2}  x={c['x']:.4g}  y={c['y']:.4g}  n_final={n_final}  {seed_str}  {sel}")
    raise SystemExit(0)


def _label_offset_for(pos: int, c: dict) -> tuple[float, float] | None:
    """Return the offset for this candidate's label, or None if it shouldn't be labeled.

    With LABEL_SELECTION empty, all frontier points get the default offset.
    Otherwise only points whose #-index or full selector is a key are labeled,
    using the offset specified in the dict.
    """
    if not LABEL_SELECTION:
        return _LABEL_OFFSET
    pos_key = f"#{pos}"
    if pos_key in LABEL_SELECTION:
        return LABEL_SELECTION[pos_key]
    sel = selector_for(c)
    if sel in LABEL_SELECTION:
        return LABEL_SELECTION[sel]
    return None


if ANNOTATE_FRONTIER:
    # When LABEL_SELECTION is non-empty we draw a dotted arrow from the box to
    # the data point, since boxes are placed far away in the free upper space.
    _draw_arrow = bool(LABEL_SELECTION)
    for pos, c in enumerate(labelable_frontier):
        offset = _label_offset_for(pos, c)
        if offset is None:
            continue
        arrowprops = (
            dict(
                arrowstyle="->",
                color="black",
                linewidth=0.8,
                alpha=0.51,
                shrinkA=2,
                shrinkB=4,
                mutation_scale=3,
            )
            if _draw_arrow
            else None
        )
        ab = AnnotationBbox(
            build_pareto_label_box(c),
            xy=(c["x"], c["y"]),
            xybox=offset,
            xycoords="data",
            boxcoords="offset points",
            frameon=True,
            pad=_LABEL_PAD,
            bboxprops=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="black",
                linewidth=0.8,
                alpha=0.51,
            ),
            arrowprops=arrowprops,
            zorder=7,
            annotation_clip=False,
        )
        _axis_for(c["y"]).add_artist(ab)


def _add_highlight_box(
    c: dict, latex: str, offset: tuple[float, float], linestyle: str = "--"
) -> None:
    """Place a rounded annotation box at `offset` from `c`.

    Same shape as the LABEL_SELECTION boxes (rounded, gray border). `linestyle`
    controls the border and connector style ("--" for dashed, "-" for solid).
    """
    _axis_for(c["y"]).add_artist(
        AnnotationBbox(
            TextArea(latex, textprops=dict(color="black", size=_LABEL_FONTSIZE)),
            xy=(c["x"], c["y"]),
            xybox=offset,
            xycoords="data",
            boxcoords="offset points",
            pad=0.4,
            bboxprops=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="black",
                linestyle=linestyle,
                linewidth=0.8,
                alpha=0.51,
            ),
            arrowprops=dict(
                arrowstyle="->",
                color="black",
                linestyle=linestyle,
                linewidth=0.8,
                alpha=0.51,
                shrinkA=2,
                shrinkB=4,
                mutation_scale=3,
            ),
            zorder=9,
            annotation_clip=False,
        )
    )


# ---- CTSketch highlight: fuzzy + max n_initial_factors, initial round ----
if SHOW_CTSKETCH_BOX:
    fuzzy_nif = [
        c["n_initial_factors"]
        for c in candidates
        if c["method"] == "fuzzy" and c.get("n_initial_factors") is not None
    ]
    if fuzzy_nif:
        max_nif = max(fuzzy_nif)
        ctsketch_points = [
            c
            for c in candidates
            if c["method"] == "fuzzy"
            and c.get("n_initial_factors") == max_nif
            and c["round_idx"] == 0
        ]
        for c in ctsketch_points:
            _ct_n_total = N_TOTAL_BY_N[args.N]
            _add_highlight_box(
                c, _apricot_label_latex(c, _ct_n_total), CTSKETCH_BOX_OFFSET, linestyle="-"
            )

# ---- Exact-only highlight (N=4 only): blue point with lowest error ----
if SHOW_EXACT_ONLY_BEST_BOX:
    exact_only_candidates = [
        c
        for c in candidates
        if c.get("source") != "sddaco"
        and c.get("n_method_mults", 0) == 0
        and c.get("n_exact_mults", 0) > 0
    ]
    if exact_only_candidates:
        best = min(exact_only_candidates, key=lambda c: c["y"])
        _add_highlight_box(
            best,
            _apricot_label_latex(best, N_TOTAL_BY_N[args.N]),
            EXACT_ONLY_BEST_BOX_OFFSET,
            linestyle="-",
        )

# ---- SDD highlight: the SDDACO candidate that compiled the most factors ----
if SHOW_SDD_BEST_BOX:
    sdd_candidates = [c for c in candidates if c.get("source") == "sddaco"]
    if sdd_candidates:
        sdd_best = max(sdd_candidates, key=lambda c: c.get("n_exact_mults", 0))
        _add_highlight_box(sdd_best, _sdd_label_latex(sdd_best), SDD_BEST_BOX_OFFSET)

# ---- Low-AP cluster highlight (rectangle + arrow + "Low AP" text) -------
if SHOW_LOW_AP_BOX:
    _x0, _x1, _y0, _y1 = LOW_AP_BOX_XYXY
    ax_bot.add_patch(
        Rectangle(
            (_x0, _y0),
            _x1 - _x0,
            _y1 - _y0,
            linewidth=0.8,
            edgecolor="black",
            facecolor="none",
            linestyle="--",
            alpha=0.7,
            zorder=8,
        )
    )
    ax_bot.annotate(
        "Low avg precis",
        xy=LOW_AP_ARROW_TARGET_XY,
        xytext=LOW_AP_TEXT_XY,
        xycoords="data",
        textcoords="data",
        fontsize=LABEL_FONTSIZE,
        ha="center",
        va="center",
        arrowprops=dict(
            arrowstyle="->",
            color="black",
            linewidth=0.8,
            alpha=0.7,
            shrinkA=2,
            shrinkB=4,
            mutation_scale=4,
        ),
        zorder=9,
        annotation_clip=False,
    )

ax_bot.set_xlabel(r"$\mathrm{Compilation\ time\ (s)}$", fontsize=AXIS_LABEL_FONTSIZE)
_YLABEL = r"$|\log(\mathrm{MC}) - \log(\mathrm{GT})|$"
if not args.no_ylabel:
    if BROKEN_AXIS:
        fig.supylabel(_YLABEL, fontsize=AXIS_LABEL_FONTSIZE)
    else:
        ax_bot.set_ylabel(_YLABEL, fontsize=AXIS_LABEL_FONTSIZE)

for _a in _AXES:
    _a.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)
    if min(c["x"] for c in candidates) > 0:
        _a.set_xscale("log")
    _a.grid(True, which="major", alpha=0.3)
    _a.grid(False, which="minor")

if BROKEN_AXIS:
    # Top panel shows everything above the break, bottom panel everything
    # below. Both panels stay linear so the broken layout reads naturally.
    _ys_above = [c["y"] for c in candidates if c["y"] >= AXIS_BREAK_HIGH]
    _ys_below = [c["y"] for c in candidates if c["y"] < AXIS_BREAK_HIGH]
    if _ys_above:
        _pad = 0.05 * (max(_ys_above) - AXIS_BREAK_HIGH)
        ax_top.set_ylim(bottom=AXIS_BREAK_HIGH, top=max(_ys_above) + _pad)
    else:
        ax_top.set_ylim(bottom=AXIS_BREAK_HIGH)
    if _ys_below:
        _ymin = min(_ys_below)
        _pad = 0.05 * (AXIS_BREAK_LOW - _ymin)
        ax_bot.set_ylim(bottom=_ymin - _pad, top=AXIS_BREAK_LOW)
    else:
        ax_bot.set_ylim(top=AXIS_BREAK_LOW)
    # Hide the spines and tick labels facing the break.
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    # Diagonal break marks at the edges of the gap.
    _BREAK_KW = dict(
        marker=[(-1, -0.5), (1, 0.5)],
        markersize=14,
        linestyle="none",
        color="black",
        mec="black",
        mew=1.2,
        clip_on=False,
    )
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **_BREAK_KW)
    ax_bot.plot([0, 1], [1, 1], transform=ax_bot.transAxes, **_BREAK_KW)
elif Y_LOG_SCALE:
    ax_bot.set_yscale("log")

# tight_layout is incompatible with broken-axis subplots; rely on bbox_inches
# at savefig time to crop anything that spills past the axes (annotations
# placed with clip_on=False often do).
if not BROKEN_AXIS:
    fig.tight_layout()
os.makedirs(OUTPUT_DIR, exist_ok=True)
output_path = f"{OUTPUT_DIR}/{OUTPUT_FILENAME}"
fig.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {output_path}")
