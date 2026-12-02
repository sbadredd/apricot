import json
import logging
import math
import os
import time

import hydra
from omegaconf import DictConfig, OmegaConf

from baselines.sdd import CNF
from baselines.sddaco import RoundRecord, SddACO
from experiments.utils.loggers import ConsoleLogger, MetricsLogger, WandBLogger

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(name)s - %(message)s",
)


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="visudo_sddaco",
)
def main(cfg: DictConfig):
    logging.info(cfg)
    loggers: list[MetricsLogger] = [ConsoleLogger()]
    if cfg.use_wandb:
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"sddaco_{int(time.time())}",
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )

    cwd = hydra.utils.get_original_cwd()
    cnf_path = os.path.join(cwd, "data", "sudoku", f"sudoku_{cfg.N}.cnf")
    cnf = CNF.from_dimacs(cnf_path)
    logging.info(f"Loaded CNF: nb_vars={cnf.nb_vars}, nb_clauses={cnf.nb_clauses()}")

    run_id = f"{int(time.time())}_{os.getpid()}"
    tracker_dir = os.path.join(cwd, cfg.sddaco.tracker_dir, f"N{cfg.N}")
    os.makedirs(tracker_dir, exist_ok=True)
    tracker_path = os.path.join(tracker_dir, f"{run_id}.json")

    rounds_log: list[dict] = []
    tracker_state = {
        "run_id": run_id,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "nb_vars": cnf.nb_vars,
        "nb_clauses": cnf.nb_clauses(),
        "rounds": rounds_log,
    }

    def write_tracker() -> None:
        tmp = tracker_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(tracker_state, f, indent=2)
        os.replace(tmp, tracker_path)

    write_tracker()
    logging.info(f"Tracker path: {tracker_path}")

    def on_round(record: RoundRecord) -> None:
        log_mc = record.log_mc_estimate
        mc_estimate = math.exp(log_mc) if log_mc < 700 else None
        entry = {
            "round": record.round,
            "remaining_factors": record.remaining_factors,
            "log_mc_estimate": log_mc,
            "mc_estimate": mc_estimate,
            "round_time_s": record.round_time_s,
            "cumulative_time_s": record.cumulative_time_s,
        }
        rounds_log.append(entry)
        for lg in loggers:
            lg.log_metrics(entry, step=record.round)
        write_tracker()

    aco = SddACO(
        cnf=cnf,
        matchmaking=cfg.sddaco.matchmaking,
        exact_matching=cfg.sddaco.exact_matching,
        seed=cfg.seed,
    )
    aco.compile(reduce_to=cfg.sddaco.reduce_to, on_round=on_round)
    logging.info(f"Tracker saved to {tracker_path}")


if __name__ == "__main__":
    main()
