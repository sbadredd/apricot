from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass
from functools import reduce
from typing import Callable, Optional

import torch
from pysdd.sdd import SddManager, SddNode
from tqdm import tqdm

from baselines.sdd import CNF, eval_sdd

from .matchmaking import Strategy, pair_factors

logger = logging.getLogger(__name__)


@dataclass
class SddFactor:
    """An SDD together with the set of CNF variable ids (1-indexed) it involves."""

    sdd: SddNode
    vars: frozenset[int]


@dataclass
class RoundRecord:
    round: int
    remaining_factors: int
    log_mc_estimate: float
    round_time_s: float
    cumulative_time_s: float


class SddACO:
    """SDD Approximated Compilation.

    Starts from leaf-SDDs (one per CNF clause), then proceeds bottom-up: each round
    pairs factors with a matchmaking strategy and conjoins each pair via `&`. At
    every round (including round 0, the leaves) the fuzzy model count is estimated
    as the product of individual factor model-probabilities times the total number
    of worlds, computed in log space.
    """

    def __init__(
        self,
        cnf: CNF,
        matchmaking: Strategy = "shared_vars",
        exact_matching: bool = False,
        seed: int = 0,
    ):
        self.cnf = cnf
        self.matchmaking = matchmaking
        self.exact_matching = exact_matching
        self.manager = SddManager(var_count=cnf.nb_vars)
        self._rng = random.Random(seed)
        self._uniform_weights = torch.full(
            (cnf.nb_vars, 2), math.log(0.5), dtype=torch.float64
        )

    def _build_clause_sdd(self, clause) -> SddNode:
        literals = [self.manager.literal(lit) for lit in clause]
        return reduce(self.manager.disjoin, literals)

    def _build_leaf_factors(self) -> list[SddFactor]:
        factors: list[SddFactor] = []
        for clause in tqdm(self.cnf.clauses, desc="Building leaf SDDs"):
            sdd = self._build_clause_sdd(clause)
            vars_ = frozenset(abs(lit) for lit in clause)
            factors.append(SddFactor(sdd=sdd, vars=vars_))
        return factors

    def _log_mc_estimate(self, factors: list[SddFactor]) -> float:
        total = 0.0
        for f in factors:
            log_prob = eval_sdd(self.manager, f.sdd, self._uniform_weights).item()
            total += log_prob
        total += self.cnf.nb_vars * math.log(2.0)
        return total

    def compile(
        self,
        reduce_to: int = 1,
        on_round: Optional[Callable[[RoundRecord], None]] = None,
    ) -> list[SddFactor]:
        """Compile until `reduce_to` factors remain.

        `on_round` is called after every round (including round 0, which is just
        the leaf-SDD compilation). The round timing covers matchmaking + SDD
        conjunction only, not the MC estimation.
        """
        t_start = time.monotonic()
        factors = self._build_leaf_factors()
        round_time = time.monotonic() - t_start
        cumulative_time = round_time
        log_mc = self._log_mc_estimate(factors)
        record = RoundRecord(
            round=0,
            remaining_factors=len(factors),
            log_mc_estimate=log_mc,
            round_time_s=round_time,
            cumulative_time_s=cumulative_time,
        )
        logger.info(
            f"Round 0: {len(factors)} leaf factors, "
            f"log_mc_estimate={log_mc:.4f}, time={round_time:.2f}s"
        )
        if on_round is not None:
            on_round(record)

        round_idx = 1
        while len(factors) > reduce_to:
            t_round_start = time.monotonic()
            matches = pair_factors(
                factors,
                strategy=self.matchmaking,
                exact=self.exact_matching,
                rng=self._rng,
            )
            new_factors: list[SddFactor] = []
            for match in tqdm(
                matches, desc=f"Round {round_idx} conjunctions", leave=False
            ):
                if len(match) == 1:
                    new_factors.append(match[0])
                    continue
                a, b = match
                conjoined = a.sdd & b.sdd
                new_factors.append(SddFactor(sdd=conjoined, vars=a.vars | b.vars))
            factors = new_factors
            round_time = time.monotonic() - t_round_start
            cumulative_time += round_time
            log_mc = self._log_mc_estimate(factors)
            record = RoundRecord(
                round=round_idx,
                remaining_factors=len(factors),
                log_mc_estimate=log_mc,
                round_time_s=round_time,
                cumulative_time_s=cumulative_time,
            )
            logger.info(
                f"Round {round_idx}: {len(factors)} factors, "
                f"log_mc_estimate={log_mc:.4f}, time={round_time:.2f}s, "
                f"cumulative={cumulative_time:.2f}s"
            )
            if on_round is not None:
                on_round(record)
            round_idx += 1
        return factors
