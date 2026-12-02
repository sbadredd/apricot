from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from functools import reduce
from typing import Optional

import torch
from symtt.symbolic import SymTensor

from apricot.configs import (
    OpConfig,
    PartitioningConfig,
    ProductAPRICOTConfig,
    TreeMultiplierConfig,
    config_to_name,
)
from apricot.mult import ProductAPRICOT, TreeMultiplier
from apricot.mult_recorder import MultiplicationRecorder
from apricot.partitioning import partition_factors


@dataclass
class PipelineResult:
    apricot_module: ProductAPRICOT
    metrics: dict
    compile_time: float


class ProductPipeline:
    def __init__(
        self,
        mult_cfg: TreeMultiplierConfig,
        apricot_cfg: ProductAPRICOTConfig,
        partitioning_cfg: PartitioningConfig,
        op_config: OpConfig,
        models: Optional[list[dict[str, int]]] = None,
        non_models: Optional[list[dict[str, int]]] = None,
    ):
        self.mult_cfg = mult_cfg
        self.apricot_cfg = apricot_cfg
        self.partitioning_cfg = partitioning_cfg
        self.op_config = op_config
        self.models = models
        self.non_models = non_models

    def compile(
        self,
        factors: list[SymTensor],
        device: Optional[torch.device] = None,
        seed: int = 0,
        record_multiplication_details: bool = True,
        tracker_path: Optional[str] = None,
        fuzzy_tracker_path: Optional[str] = None,
        eliminate_names: Optional[list[str]] = None,
        var_order: Optional[list[str]] = None,
        contraction: str = "tree",
        max_elim_gib: float = 12.0,
    ) -> PipelineResult:
        metrics: dict = {}
        n_original_factors = len(factors)
        metrics["num_original_factors"] = n_original_factors
        metrics["avg_original_factor_varsize"] = sum(f.numel() for f in factors) / len(factors)
        metrics["min_original_factor_varsize"] = min(f.numel() for f in factors)
        metrics["max_original_factor_varsize"] = max(f.numel() for f in factors)

        compile_start = time.time()

        partitioning_cfg = self.partitioning_cfg
        if partitioning_cfg.num_partitions is not None:
            parti_start = time.time()
            partitions = partition_factors(
                factors,
                method=partitioning_cfg.method,
                num_partitions=partitioning_cfg.num_partitions,
                seed=seed,
            )
            factors = [reduce(lambda a, b: a * b, partition) for partition in partitions]
            parti_time = time.time() - parti_start
        elif partitioning_cfg.max_size > 0:
            parti_start = time.time()
            partitions = partition_factors(
                factors,
                method=partitioning_cfg.method,
                max_size=partitioning_cfg.max_size,
                seed=seed,
            )
            factors = [reduce(lambda a, b: a * b, partition) for partition in partitions]
            parti_time = time.time() - parti_start
        else:
            parti_time = 0.0

        metrics["num_partitions"] = len(factors)
        metrics["avg_partitions_varsize"] = sum(f.numel() for f in factors) / len(factors)
        metrics["min_partitions_varsize"] = min(f.numel() for f in factors)
        metrics["max_partitions_varsize"] = max(f.numel() for f in factors)
        metrics["avg_partitions_numvars"] = sum(len(f.named_dims) for f in factors) / len(factors)
        metrics["partitioning_time"] = parti_time
        metrics["rmax"] = self.apricot_cfg.rmax
        metrics["rmax_init"] = self.apricot_cfg.rmax_init
        metrics["rmax_exact"] = self.apricot_cfg.rmax_exact

        op_name = config_to_name(self.op_config)
        op_kwargs = {k: v for k, v in asdict(self.op_config).items() if k != "name"}
        mult_cfg = self.mult_cfg
        if record_multiplication_details:
            recorder = MultiplicationRecorder(
                record_fuzzy=mult_cfg.record_fuzzy,
                record_global_metrics=mult_cfg.record_global_metrics,
                models=self.models,
                non_models=self.non_models,
                tracker_path=tracker_path,
                fuzzy_tracker_path=fuzzy_tracker_path,
            )
        else:
            recorder = None
        multiplier = TreeMultiplier(
            method=op_name,
            method_kwargs=op_kwargs,
            tree_width=mult_cfg.tree_width,
            ntries=mult_cfg.ntries,
            matchmaking=mult_cfg.matchmaking,
            double_precision=mult_cfg.double_precision,
            orthogonalize=mult_cfg.orthogonalize,
            extract_scale=mult_cfg.extract_scale,
            start_with_standard=mult_cfg.start_with_standard,
            strict_reduce_to=mult_cfg.strict_reduce_to,
            offload_to_cpu=mult_cfg.offload_to_cpu,
            recorder=recorder,
        )
        apricot_cfg = self.apricot_cfg
        apricot_module = ProductAPRICOT(
            factors=factors,
            multiplier=multiplier,
            device=device,
            eps=apricot_cfg.eps,
            rtol=apricot_cfg.rtol,
            tt_svd_double=apricot_cfg.tt_svd_double,
            reduce_to=apricot_cfg.reduce_to,
            rmax=apricot_cfg.rmax,
            rmax_init=apricot_cfg.rmax_init,
            rmax_exact=apricot_cfg.rmax_exact,
            seed=seed,
            initial_compilation_time=time.time() - compile_start,
            eliminate_names=eliminate_names,
            var_order=var_order,
            contraction=contraction,
            max_elim_gib=max_elim_gib,
        )
        compile_time = time.time() - compile_start
        return PipelineResult(apricot_module=apricot_module, metrics=metrics, compile_time=compile_time)
