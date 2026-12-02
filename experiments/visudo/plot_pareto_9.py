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

# Render text via LaTeX (with xcolor). Required for the colored tag diagrams.
USE_TEX: bool = True
OUTPUT_FORMAT: str = "pdf"  # "pdf", "ps", or "png"

_LATEX_PREAMBLE = "\n".join(
    [
        r"\usepackage{xcolor}",
        r"\usepackage{amsmath}",
        r"\newcommand{\TTSVD}{\text{TT\text{-}SVD}}",
        r"\newcommand{\KC}{\text{KC}}",
    ]
)

if USE_TEX:
    plt.rcParams["text.usetex"] = True
    plt.rcParams["text.latex.preamble"] = _LATEX_PREAMBLE
    # PGF backend: routes the figure through pdflatex, which handles xcolor
    # natively (unlike the dvips → ps2pdf path used for the default pdf backend).
    plt.rcParams["pgf.texsystem"] = "pdflatex"
    plt.rcParams["pgf.rcfonts"] = False
    plt.rcParams["pgf.preamble"] = _LATEX_PREAMBLE

# Arrow glyph between header fragments — needs math mode under usetex.
ARROW_TXT: str = r" $\rightarrow$ " if USE_TEX else " → "


# Total problem size N for the leading position in the LaTeX diagram tags.
N_TOTAL_BY_N: dict[int, int] = {9: 810, 6: 216, 4: 56}

# How method names appear in the LaTeX label, under the RMUL arrow.
METHOD_LATEX_NAME: dict[str, str] = {
    "HTTRound": r"\text{TT-Round}",
    "HaTT": r"\text{HaTT}",
    "TCI": r"\text{TCI}",
    "RSI": r"\text{RSI}",
}

# Colors for label fragments.
COLOR_INITIAL = "teal"  # initial factor approximation
COLOR_FUZZY = "magenta"  # fuzzy multiplications
COLOR_EXACT = "darkorange"  # exact multiplications
COLOR_METHOD = "darkviolet"  # operator approximation

# Single color for all candidate points (no per-method coloring).
POINT_COLOR = "steelblue"
# Color for SDD+Fuzzy points loaded from sddaco_trackers/.
COLOR_SDDACO = "darkgreen"

# If True, also load points from sddaco_trackers/N{N}/*.json and plot them in
# COLOR_SDDACO with a simpler annotation (no rmax / rank values).
INCLUDE_SDDACO: bool = True

# Offset (in points) applied to every Pareto annotation. Negative x/y push the
# label down-left from the marker.
LABEL_OFFSET: tuple[float, float] = (-15, -35)

# Drop candidates whose MC estimate falls below this floor (also excludes
# negatives). Set to 0 to keep all positive values.
MC_MIN_EPS: float = 0

# Drop candidates whose MC estimate exceeds this ceiling (per-N override).
# Falls back to MC_MAX_DEFAULT for any N not listed.
MC_MAX_DEFAULT: float = 1e37
MC_MAX_BY_N: dict[int, float] = {4: 10e4, 6: 10e12}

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
args = parser.parse_args()


# ---- Manual label selection / placement ---------------------------------
# Maps a selector to (dx, dy) offset in points for the label box.
# Selector is either a positional index (e.g. "#3") or the long stable form
# printed by --list-frontier (e.g. "apricot:HTTRound:nif=750:r_init=30:r_e=30:
# r=500:rd=22"). If LABEL_SELECTION is empty, every frontier point gets a
# label at the default offset (LABEL_OFFSET); otherwise only the points whose
# #-index OR full selector is a key of this dict are labeled, each at the
# specified offset, and connected to the data point with a dotted arrow.
LABEL_SELECTION: dict[str, tuple[float, float]] = {
    "#0": (150, 0),
    # "#1": (120, 250),
    "#5": (80, 215),
    "#10": (30, 150),
    "#16": (50, 150),
}

# ---- Always-on highlight boxes ------------------------------------------
# Two extra annotations that are not driven by LABEL_SELECTION:
#   * CTSketch  : the fuzzy initial-round point with the largest
#                 n_initial_factors. Drawn with a small-caps "(CTSketch)"
#                 caption above a dotted box.
#   * SDD-best  : the SDDACO candidate that compiled the most factors
#                 (max n_exact_mults). Drawn as an unnamed dotted box.
# Each can be toggled and repositioned independently.
SHOW_CTSKETCH_BOX: bool = True
CTSKETCH_BOX_OFFSET: tuple[float, float] = (100, 280)

SHOW_SDD_BEST_BOX: bool = True
SDD_BEST_BOX_OFFSET: tuple[float, float] = (180, 30)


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

# ---- Font sizes (tune for the paper) -----------------------------------
# Size of the colored LaTeX diagrams inside each annotation box.
LABEL_FONTSIZE: int = 50
# Size of the x/y axis labels.
AXIS_LABEL_FONTSIZE: int = 55
# Size of the tick labels on both axes.
TICK_FONTSIZE: int = 40

# ---- Marker sizes (matplotlib `s=` units, area in pt^2) ---------------
# Off-frontier (faded background) candidates.
MARKER_SIZE_OFF_FRONTIER: int = 60
# Frontier points that pass the AP filter (the ones that get labeled).
MARKER_SIZE_FRONTIER: int = 220
# Frontier points that fail the AP filter (drawn dimmed).
MARKER_SIZE_FRONTIER_DIM: int = 90

_LABEL_FONTSIZE = LABEL_FONTSIZE
_LABEL_PAD = 0.3
_LABEL_OFFSET = LABEL_OFFSET

# If True, render the y-axis with a log scale instead of linear.
Y_LOG_SCALE: bool = True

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
HIDE_LOW_AP: bool = True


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

fig, ax = plt.subplots(figsize=(14, 9))

_SOURCE_COLOR = {"apricot": POINT_COLOR, "sddaco": COLOR_SDDACO}


def _color_for(c: dict) -> str:
    return _SOURCE_COLOR.get(c.get("source", "apricot"), POINT_COLOR)


if SHOW_ALL_CANDIDATES:
    for src, color in _SOURCE_COLOR.items():
        xs = [c["x"] for c in candidates if c.get("source", "apricot") == src]
        ys = [c["y"] for c in candidates if c.get("source", "apricot") == src]
        if not xs:
            continue
        ax.scatter(xs, ys, color=color, alpha=0.2, s=MARKER_SIZE_OFF_FRONTIER, zorder=2)

# Frontier: sorted by x for the connecting line
frontier_sorted = sorted(frontier_idx, key=lambda i: candidates[i]["x"])
fx = [candidates[i]["x"] for i in frontier_sorted]
fy = [candidates[i]["y"] for i in frontier_sorted]
ax.plot(fx, fy, color="black", linestyle="--", alpha=0.51, linewidth=2.4, zorder=4)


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
    if passes_ap(c):
        ax.scatter(
            c["x"],
            c["y"],
            color=color,
            s=MARKER_SIZE_FRONTIER,
            edgecolors="black",
            linewidths=1.4,
            zorder=6,
        )
    else:
        ax.scatter(
            c["x"],
            c["y"],
            color=color,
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

    parts.append(
        r"\textcolor{teal}{\underset{\text{ ("
        + str(c["rmax_init"])
        + r")}}{\overset{\TTSVD}{\to}}}"
    )

    n_exact_mults = c.get("n_exact_mults", 0)
    if n_exact_mults > 0:
        parts.append(
            r"\textcolor{orange}{\underset{\text{ ("
            + str(c["rmax_exact"])
            + r")}}{\overset{\text{"
            + f"{n_exact_mults}x"
            + r"}}{\to}}}"
        )

    n_method_mults = c.get("n_method_mults", 0)
    if n_method_mults > 0:
        method_tex = METHOD_LATEX_NAME.get(method, r"\text{" + str(method) + r"}")
        parts.append(
            r"\textcolor{violet}{\underset{\text{ ("
            + str(c["rmax"])
            + r")}}{\overset{\text{"
            + f"{n_method_mults}x"
            + r"}\,"
            + method_tex
            + r"}{\to}}}"
        )

    parts.append(r"\textcolor{magenta}{" + str(k) + r"}")
    return "$" + r"\,".join(parts) + "$"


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
        print(f"  #{pos:<2}  x={c['x']:.4g}  y={c['y']:.4g}  {sel}")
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
                linewidth=1.6,
                alpha=0.51,
                shrinkA=2,
                shrinkB=4,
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
                linewidth=1.6,
                alpha=0.51,
            ),
            arrowprops=arrowprops,
            zorder=7,
        )
        ax.add_artist(ab)


def _add_highlight_box(c: dict, latex: str, offset: tuple[float, float]) -> None:
    """Place a dashed-bordered, rounded annotation box at `offset` from `c`.

    Same shape as the LABEL_SELECTION boxes (rounded, gray border) but with a
    dashed border to mark the box as a special highlight. The connector
    arrow uses the same gray-dotted style as the LABEL_SELECTION boxes.
    """
    ax.add_artist(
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
                linestyle="--",
                linewidth=1.6,
                alpha=0.51,
            ),
            arrowprops=dict(
                arrowstyle="->",
                color="black",
                linestyle="--",
                linewidth=1.6,
                alpha=0.51,
                shrinkA=2,
                shrinkB=4,
            ),
            zorder=9,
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
            _add_highlight_box(c, _apricot_label_latex(c, _ct_n_total), CTSKETCH_BOX_OFFSET)
            ax.annotate(
                r"(\textsc{CTSketch})",
                xy=(c["x"], c["y"]),
                xytext=(CTSKETCH_BOX_OFFSET[0] - 70, CTSKETCH_BOX_OFFSET[1] + 45),
                textcoords="offset points",
                fontsize=_LABEL_FONTSIZE,
                color="gray",
                ha="left",
                va="bottom",
                zorder=10,
            )

# ---- SDD highlight: the SDDACO candidate that compiled the most factors ----
if SHOW_SDD_BEST_BOX:
    sdd_candidates = [c for c in candidates if c.get("source") == "sddaco"]
    if sdd_candidates:
        sdd_best = max(sdd_candidates, key=lambda c: c.get("n_exact_mults", 0))
        _add_highlight_box(sdd_best, _sdd_label_latex(sdd_best), SDD_BEST_BOX_OFFSET)

ax.set_xlabel(r"$\mathrm{Compilation\ time\ (s)}$", fontsize=AXIS_LABEL_FONTSIZE)
ax.set_ylabel(
    r"$|\log_{10}(\mathrm{MC}) - \log_{10}(\mathrm{GT})|$",
    fontsize=AXIS_LABEL_FONTSIZE,
)
ax.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)
if Y_LOG_SCALE:
    ax.set_yscale("log")
if min(c["x"] for c in candidates) > 0:
    ax.set_xscale("log")
ax.grid(True, which="major", alpha=0.3)
ax.grid(False, which="minor")

fig.tight_layout()
os.makedirs(OUTPUT_DIR, exist_ok=True)
output_path = f"{OUTPUT_DIR}/{OUTPUT_FILENAME}"
fig.savefig(output_path, dpi=150)
plt.close(fig)
print(f"Saved {output_path}")
