import logging
import os
import time

import hydra
import torch
from omegaconf import DictConfig

from baselines.sdd import CNF, SddAlgebra
from experiments.utils.loggers import ConsoleLogger, MetricsLogger, WandBLogger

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
                name=cfg.wandb.name or f"sdd_{int(time.time())}",
                config=cfg,
            )
        )

    cnf_path = os.path.join(hydra.utils.get_original_cwd(), "data", "sudoku", f"sudoku_{cfg.N}.cnf")
    cnf = CNF.from_dimacs(cnf_path)
    start = time.time()
    sdd_algebra = SddAlgebra()
    model_prob = sdd_algebra.cnf_val(cnf)
    # model_count = model_prob * 2 ** cnf.nb_vars: in log_space
    model_count = model_prob + cnf.nb_vars * torch.log(torch.tensor(2.0))
    model_count = torch.exp(model_count)
    end = time.time()
    print("Time taken (s):", end - start)
    print("Result", model_count)


if __name__ == "__main__":
    main()
