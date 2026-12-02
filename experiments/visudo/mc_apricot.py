import logging
import os
import random
import time

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from apricot import ProductPipeline
from apricot.configs import (
    OpConfig,
    PartitioningConfig,
    ProductAPRICOTConfig,
    TreeMultiplierConfig,
)
from experiments.utils.loggers import ConsoleLogger, MetricsLogger, WandBLogger
from experiments.visudo.programs import (
    get_constraints_factors,
)
from experiments.visudo.utils import (
    load_known_models,
    sample_non_models,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(name)s - %(message)s",
)


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="visudo",
)
def main(cfg: DictConfig):
    logging.info(cfg)
    loggers: list[MetricsLogger] = [ConsoleLogger()]

    if cfg.use_wandb:
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"apricot_{int(time.time())}",
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )

    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True

    mult_cfg: TreeMultiplierConfig = instantiate(cfg.product_apricot.tree_mult)
    apricot_cfg: ProductAPRICOTConfig = instantiate(cfg.product_apricot.product_apricot)
    partitioning_cfg: PartitioningConfig = instantiate(cfg.product_apricot.partitioning)
    op_config: OpConfig = instantiate(cfg.product_apricot.op_config)

    cwd = hydra.utils.get_original_cwd()
    known_models = load_known_models(os.path.join(cwd, cfg.known_models_dir), N=cfg.N)
    logging.info(f"Loaded {len(known_models)} known models for N={cfg.N} for evaluation")

    known_non_models = sample_non_models(N=cfg.N, k=1000)
    logging.info(f"Sampled {len(known_non_models)} known non-models for N={cfg.N} for evaluation")

    factors = get_constraints_factors(N=cfg.N)

    run_id = f"{int(time.time())}_{os.getpid()}"
    tracker_dir = os.path.join(cwd, "mult_trackers", f"N{cfg.N}")
    os.makedirs(tracker_dir, exist_ok=True)
    tracker_path = os.path.join(tracker_dir, f"{run_id}.json")
    fuzzy_tracker_path = (
        os.path.join(tracker_dir, f"{run_id}_fuzzy.json") if mult_cfg.record_fuzzy else None
    )

    pipeline = ProductPipeline(
        mult_cfg=mult_cfg,
        apricot_cfg=apricot_cfg,
        partitioning_cfg=partitioning_cfg,
        op_config=op_config,
        models=known_models,
        non_models=known_non_models,
    )
    result = pipeline.compile(
        factors=factors,
        device=device,
        seed=cfg.seed,
        tracker_path=tracker_path,
        fuzzy_tracker_path=fuzzy_tracker_path,
    )
    for logger in loggers:
        logger.log_metrics(result.metrics)
    logging.info(f"Total APRICOT compilation time: {result.compile_time:.2f} seconds")

if __name__ == "__main__":
    main()
