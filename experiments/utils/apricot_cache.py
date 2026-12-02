from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from symtt.symbolic import SymTensor

from apricot import ProductPipeline
from apricot.configs import config_to_name
from apricot.pipeline import PipelineResult

logger = logging.getLogger(__name__)


def _build_fingerprint_payload(
    pipeline: ProductPipeline,
    factors_id: str,
    seed: int,
    eliminate_names: Optional[list[str]] = None,
    var_order: Optional[list[str]] = None,
    contraction: str = "tree",
    max_elim_gib: float = 12.0,
) -> dict[str, Any]:
    op_cfg = pipeline.op_config
    if not is_dataclass(op_cfg):
        raise TypeError(f"op_config must be a dataclass, got {type(op_cfg)}")
    # A caller-supplied variable order changes the compiled module, so it must key the
    # cache — but the key is only *added* when one is given, so entries written before
    # `var_order` existed still hash the same and stay valid.
    extra = {"var_order": list(var_order)} if var_order else {}
    # Same for the contraction strategy: only keyed when it differs from the default, so
    # every entry written before `contraction` existed still hashes the same.
    if contraction != "tree":
        extra["contraction"] = contraction
    if max_elim_gib != 12.0:
        extra["max_elim_gib"] = max_elim_gib
    return {
        **extra,
        "factors_id": factors_id,
        "seed": int(seed),
        "mult_cfg": asdict(pipeline.mult_cfg),
        "apricot_cfg": asdict(pipeline.apricot_cfg),
        "partitioning_cfg": asdict(pipeline.partitioning_cfg),
        "op_config": {"name": config_to_name(op_cfg), **asdict(op_cfg)},
        # Eager elimination changes the compiled module, so it must key the cache.
        "eliminate_names": list(eliminate_names) if eliminate_names else None,
    }


def _fingerprint(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _save_deep(obj: Any, path: Path) -> None:
    """``torch.save`` with headroom for deeply nested modules.

    An unpartitioned compile chains hundreds of factors, and pickling that graph exceeds
    CPython's default 1000-frame recursion limit. Raising the limit alone risks blowing the
    C stack, so the save runs on a thread with a large stack instead.
    """
    error: list[BaseException] = []

    def _run() -> None:
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_limit, 100_000))
        try:
            torch.save(obj, path)
        except BaseException as e:  # re-raised on the calling thread
            error.append(e)
        finally:
            sys.setrecursionlimit(old_limit)

    old_stack = threading.stack_size(512 * 1024 * 1024)
    try:
        t = threading.Thread(target=_run)
        t.start()
        t.join()
    finally:
        threading.stack_size(old_stack)
    if error:
        raise error[0]


def compile_or_load_cached(
    pipeline: ProductPipeline,
    factors: list[SymTensor],
    factors_id: str,
    device: torch.device,
    seed: int,
    cache_dir: Optional[Path],
    record_multiplication_details: bool = True,
    tracker_path: Optional[str] = None,
    fuzzy_tracker_path: Optional[str] = None,
    eliminate_names: Optional[list[str]] = None,
    var_order: Optional[list[str]] = None,
    contraction: str = "tree",
    max_elim_gib: float = 12.0,
) -> tuple[PipelineResult, bool]:
    """Compile the pipeline, reusing a saved ``PipelineResult`` when possible.

    The cache key is a hash of the pipeline configs (mult, apricot, partitioning,
    op), the opaque ``factors_id`` (must uniquely identify the factor set), and
    ``seed``. On miss, ``pipeline.compile`` runs and the result is written to
    ``cache_dir/<hash>.pt`` with a ``<hash>.json`` sidecar holding the human-
    readable config payload.

    Returns ``(result, cache_hit)``.
    """
    if cache_dir is None:
        result = pipeline.compile(
            factors=factors,
            device=device,
            seed=seed,
            record_multiplication_details=record_multiplication_details,
            tracker_path=tracker_path,
            fuzzy_tracker_path=fuzzy_tracker_path,
            eliminate_names=eliminate_names,
            var_order=var_order,
            contraction=contraction,
            max_elim_gib=max_elim_gib,
        )
        return result, False

    cache_dir = Path(cache_dir)
    payload = _build_fingerprint_payload(
        pipeline, factors_id, seed, eliminate_names, var_order, contraction,
        max_elim_gib,
    )
    fp = _fingerprint(payload)
    pt_path = cache_dir / f"{fp}.pt"
    meta_path = cache_dir / f"{fp}.json"

    if pt_path.exists():
        try:
            logger.info(f"Loading cached APRICOT module from {pt_path}")
            result: PipelineResult = torch.load(
                pt_path, map_location=device, weights_only=False
            )
            mod = result.apricot_module
            mod.tt_factors = [f.to(device) for f in mod.tt_factors]
            # Pre-broadcasted forward matches (lazy attr on ProductAPRICOT) cache
            # tensors on the original device — drop them so the next forward
            # rebuilds on the new device.
            if hasattr(mod, "_forward_matches"):
                del mod._forward_matches
            # Mirror tracker rounds into the current run directory so callers
            # that read the JSON sidecar still find it where they expect.
            recorder = getattr(getattr(mod, "multiplier", None), "recorder", None)
            if tracker_path and recorder is not None:
                Path(tracker_path).parent.mkdir(parents=True, exist_ok=True)
                with open(tracker_path, "w") as fh:
                    json.dump(recorder._tracker, fh, indent=2)
            return result, True
        except Exception as e:
            logger.warning(
                f"Failed to load APRICOT cache at {pt_path} ({e!r}); recompiling."
            )

    result = pipeline.compile(
        factors=factors,
        device=device,
        seed=seed,
        record_multiplication_details=record_multiplication_details,
        tracker_path=tracker_path,
        fuzzy_tracker_path=fuzzy_tracker_path,
        eliminate_names=eliminate_names,
        var_order=var_order,
        contraction=contraction,
        max_elim_gib=max_elim_gib,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = pt_path.with_name(f"{pt_path.name}.{os.getpid()}.tmp")
    try:
        # Write to a temp file and rename: a reader either sees no entry or a complete
        # one, never the half-written file a concurrent run would otherwise pick up.
        _save_deep(result, tmp_path)
        os.replace(tmp_path, pt_path)
        with open(meta_path, "w") as fh:
            json.dump({"fingerprint": fp, **payload}, fh, indent=2)
        logger.info(f"Saved compiled APRICOT module to {pt_path}")
    except Exception as e:
        # Never leave a partial entry behind: later runs would load it, fail, and
        # recompile with a confusing error rather than a clean miss.
        tmp_path.unlink(missing_ok=True)
        logger.warning(f"Failed to write APRICOT cache to {pt_path}: {e!r}")
    return result, False
