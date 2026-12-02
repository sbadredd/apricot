"""Aggregate a multi-seed queue.sh run into mean±std tables.

The queue's ``progress.log`` records every job command; each job's stdout lives in
``job_<md5[:8]>.log`` (the tag queue.sh derives from the command line). The command
carries the config (``main_<method>``, ``N=``, ``seed=``, ``program=``); the job log
names the opaque results dir ("Saving results to ..."). Joining the two recovers the
mapping the opaque dir names deliberately do not encode.

Usage:  python -m experiments.utils.collect_seed_queue logs/mul_seeds [logs/add_seeds ...]
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METRICS = [  # (json key in the last epoch record, short column name)
    ("test/loss_epoch", "loss"),
    ("test/input_digit_acc_epoch", "input_digit"),
    ("test/output_digit_acc_epoch", "output_digit"),
    ("test/output_number_acc_epoch", "output_number"),
    ("test/sum_acc_epoch", "sum"),          # mnistadd only
    ("test/product_acc_epoch", "product"),  # mnistmul only
]


def job_results(logdir: Path, job: str) -> dict | None:
    tag = hashlib.md5((job + "\n").encode()).hexdigest()[:8]
    log = logdir / f"job_{tag}.log"
    if not log.exists():
        return None
    m = None
    for line in log.read_text(errors="replace").splitlines():
        hit = re.search(r"Saving results to (\S+)", line)
        if hit:
            m = hit.group(1)
    if m is None:
        return None
    path = Path(m) / "training_results.json"
    if not path.exists():
        return None
    hist = json.load(open(path))
    return hist[-1] if isinstance(hist, list) else hist


def main() -> None:
    rows: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for arg in sys.argv[1:]:
        logdir = Path(arg)
        seen = set()
        for line in (logdir / "progress.log").read_text().splitlines():
            hit = re.match(r"\[gpu\d\] DONE rc=(\d+) \(\d+s\) (.*)", line)
            if not hit or hit.group(1) != "0" or hit.group(2) in seen:
                continue
            job = hit.group(2)
            seen.add(job)
            method = re.search(r"main_(\w+)", job).group(1)
            n = int(re.search(r"\bN=(\d+)", job).group(1))
            seed = int(re.search(r"\bseed=(\d+)", job).group(1))
            prog = re.search(r"\bprogram=(\w+)", job)
            key = (n, method, prog.group(1) if prog else "-")
            last = job_results(logdir, job)
            if last is None:
                print(f"WARNING: no results found for {job}", file=sys.stderr)
                continue
            rows[key]["_seed"].append(seed)
            for jk, name in METRICS:
                if jk in last:
                    rows[key][name].append(float(last[jk]))

    cols = [name for _, name in METRICS]
    print("| N | method | program | seeds |" + "".join(f" {c} |" for c in cols))
    print("|" + "---|" * (4 + len(cols)))
    for key in sorted(rows):
        n, method, prog = key
        r = rows[key]
        cells = []
        for c in cols:
            v = r.get(c)
            if not v:
                cells.append("-")
            elif len(v) == 1:
                cells.append(f"{v[0]:.3f}")
            else:
                cells.append(f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}")
        print(f"| {n} | {method} | {prog} | {len(r['_seed'])} |"
              + "".join(f" {c} |" for c in cells))


if __name__ == "__main__":
    main()
