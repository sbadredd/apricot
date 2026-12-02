from __future__ import annotations

import logging
import math
import os
import random
import traceback
from collections import defaultdict
from dataclasses import dataclass
from functools import reduce
from operator import mul
from typing import Generic, Literal, Optional, TypeVar

import kahypar
from symtt.symbolic import SymTensor, SymTT

logger = logging.getLogger(__name__)


T = TypeVar("T", SymTensor, SymTT)


@dataclass
class _FactorWrapper(Generic[T]):
    factor: T

    @property
    def names(self) -> set[str]:
        return set(self.factor.names)

    @property
    def named_dims(self) -> dict[str, int]:
        return self.factor.named_dims

    def dim_of_name(self, name: str) -> int:
        return self.factor.dim_of_name(name)

    @property
    def numel(self) -> int:
        return self.factor.physical_numel()


@dataclass
class Partition(Generic[T]):
    factors: list[_FactorWrapper[T]]

    @property
    def scope(self) -> set[str]:
        return set.union(*[f.names for f in self.factors])

    @property
    def named_dims(self) -> dict[str, int]:
        return reduce(lambda a, b: {**a, **b.named_dims}, self.factors, {})

    @property
    def size(self) -> int:
        named_dims = self.named_dims
        size = reduce(mul, named_dims.values(), 1)
        return size

    @property
    def log_size(self) -> float:
        log_size = 0.0
        for name in self.scope:
            # All factors sharing a variable must agree on its dimension
            for f in self.factors:
                if name in f.names:
                    log_size += math.log(f.dim_of_name(name))
                    break
        return log_size

    def get_report(self) -> str:
        """Get stats of the hypergraph representing the partition."""
        num_nodes = len(self.factors)
        num_edges = len(self.scope)
        num_pins = sum(len(f.names) for f in self.factors)
        return f"Partition has {num_nodes} nodes, {num_edges} edges, and {num_pins} pins."


def partition_factors(
    factors: list[T],
    method: Literal["hg_partitioning", "random"] = "hg_partitioning",
    num_partitions: Optional[int] = None,
    max_size: int = int(1e8),
    seed: int = 42,
) -> list[list[T]]:
    """Partition tensor factors under size constraints.

    If using "hg_partitioning" method, this function constructs composite tensor factors such that:

    1. Shared variables between the different partitions are minimized using
       hypergraph partitioning (KahyPar).
    2. The exact tensor size of each composite factor, computed as the
       product of the dimensions of the union of its variables, never
       exceeds `max_size`.

    The number of resulting partitions can either be given, or maximized under the size constraint
    if not provided. In this case, the algorithm uses a recursive bisection routine.

    Args:
        factors: List of TensorFactors or TTFactors to partition.
        method: Grouping method to use. "hg_partitioning" or "random" is supported.
        num_partitions: Number of partitions. If none, maximized under the size constraint.
        max_size: Maximum allowed number of elements in each composite factor.
        seed: Random seed for reproducibility.

    Returns:
        A list of partitions (i.e., lists) of TensorFactors or TTFactors, each satisfying the size constraint.

    Raises:
        MemoryError: If an individual factor already exceeds max_size.
    """
    if not factors:
        return []

    # Wrap factors while maintaining the generic type T
    wrapped_factors: list[_FactorWrapper[T]] = [_FactorWrapper(f) for f in factors]

    # Check the underlying factor type of the first element
    if isinstance(wrapped_factors[0].factor, SymTT):
        if num_partitions is None:
            raise ValueError("num_partitions must be specified when factors are TTFactors.")
        logger.info("Ignoring max_size argument, which is not applicable to TTFactors.")

    partitions: list[Partition[T]] = []

    if method == "hg_partitioning":
        if num_partitions is not None:
            if num_partitions <= 1:
                partitions = [Partition(factors=wrapped_factors)]
            else:
                partitions = _kahypar_split_group(
                    Partition(factors=wrapped_factors),
                    k=num_partitions,
                    config="cut_rKaHyPar_sea20",
                    seed=seed,
                )
        else:
            # Recursive bisection based on max_size
            max_log_size: float = math.log(max_size)
            partitions = [Partition(factors=wrapped_factors)]
            partitions = _recursive_split(partitions, max_log_size, seed=seed)
            partitions = _local_consolidation_search(partitions, max_log_size=max_log_size)

    elif method == "random":
        indices = list(range(len(wrapped_factors)))
        rng = random.Random(seed)
        rng.shuffle(indices)

        if num_partitions is not None:
            partitions = _simple_k_way_split(wrapped_factors, indices, num_partitions)
        else:
            current = Partition(factors=[wrapped_factors[indices[0]]])
            for i in indices[1:]:
                f = wrapped_factors[i]
                merged_dims = {**current.named_dims, **f.named_dims}
                size = reduce(mul, merged_dims.values(), 1)
                if size <= max_size:
                    current.factors.append(f)
                else:
                    partitions.append(current)
                    current = Partition(factors=[f])
            partitions.append(current)

    # Validation: If num_partitions was forced, we might have violated max_size.
    # Only matters for TensorFactors, since TTFactors don't have a well-defined size here.
    if num_partitions is not None and isinstance(wrapped_factors[0].factor, SymTensor):
        for i, p in enumerate(partitions):
            p_size = p.size
            if p_size > max_size:
                logger.warning(
                    "Partition %d exceeds max_size (%d > %d, i.e., %.2f GB > %.2f GB). "
                    "This occurred because `num_partitions`=%d was enforced.",
                    i,
                    p_size,
                    max_size,
                    p_size / 1e9,
                    max_size / 1e9,
                    num_partitions,
                )

    num_partitions = len(partitions)
    avg_vars = sum(len(p.scope) for p in partitions) / num_partitions
    min_vars = min(len(p.scope) for p in partitions)
    max_vars = max(len(p.scope) for p in partitions)
    logger.info(
        f"Partitioning method: {method}, num_partitions: {num_partitions}, "
        f"avg_vars_per_partition: {avg_vars:.2f}, min_vars: {min_vars}, max_vars: {max_vars}"
    )

    return [[f.factor for f in p.factors] for p in partitions]


class TrivialHypergraphError(RuntimeError):
    """Raised when a hypergraph is too small or degenerate for KaHyPar."""

    def __init__(self, message: str):
        super().__init__(message)


def _recursive_split(
    partitions: list[Partition[T]],
    max_log_size: float,
    seed: int = 42,
) -> list[Partition[T]]:
    """Recursively split partitions until all satisfy the exact size constraint."""
    result: list[Partition[T]] = []

    for partition in partitions:
        log_size = partition.log_size

        if log_size <= max_log_size:
            result.append(partition)
            continue

        if len(partition.factors) == 1:
            raise MemoryError(
                "Single factor exceeds the maximum allowed composite size: "
                f"{partition.factors[0].names}"
            )
        # Recursive step uses k=2
        subgroups = _kahypar_split_group(partition, k=2, seed=seed)
        result.extend(_recursive_split(subgroups, max_log_size, seed=seed))

    return result


def _build_group_hypergraph(
    partition: Partition[T], k: int, use_weights: bool = False
) -> kahypar.Hypergraph:
    """Build a KahyPar hypergraph (CSR-like incidence format).

    Partitions are vertices, variables are hyperedges, and an edge connects all partitions that
    share the variable. We aim to run a

    If `use_weights` is True, edge weights are set to the log of the variable dimension, and
    node weights are set to 1. Otherwise, all weights are set to 1.
    """
    variable_to_vertices: defaultdict[str, list[int]] = defaultdict(list)
    for v_idx, f in enumerate(partition.factors):
        for name in sorted(f.names):
            variable_to_vertices[name].append(v_idx)

    hyperedges: list[list[int]] = []
    edge_weights: list[int] = []
    for name, vertices in variable_to_vertices.items():
        if len(vertices) >= 2:
            hyperedges.append(vertices)
            dim = partition.factors[vertices[0]].dim_of_name(name)
            edge_weights.append(int(math.log(dim)) if use_weights else 1)

    num_nodes: int = len(partition.factors)
    num_edges: int = len(hyperedges)

    # This is for CSR formatting
    # edge vector a flattened list of all hyperedges' vertices, and index vector points to the
    # start of each hyperedge in the edge vector.
    # e.g., if we have hyperedges [[0,2], [1,3,4]], then
    # edge_vector = [0,2,1,3,4]
    # index_vector = [0,2,5] (edge 0 starts at index 0, edge 1 starts at index 2, total length is 5)
    index_vector: list[int] = [0] * (num_edges + 1)
    edge_vector: list[int] = []

    offset = 0
    for e_id, verts in enumerate(hyperedges):
        index_vector[e_id] = offset
        edge_vector.extend(verts)
        offset += len(verts)
    index_vector[num_edges] = offset

    node_weights: list[int] = [1] * num_nodes

    return kahypar.Hypergraph(
        num_nodes,
        num_edges,
        index_vector,
        edge_vector,
        k,
        edge_weights=edge_weights,
        node_weights=node_weights,
    )


def _kahypar_split_group(
    partition: Partition[T], k: int, config: str = "fast_safe_cut", seed: int = 42
) -> list[Partition[T]]:
    """Split one partition into k blocks using KahyPar."""
    num_factors = len(partition.factors)
    k = min(k, num_factors)

    if num_factors <= 1 or k <= 1:
        return [partition]

    try:
        hypergraph = _build_group_hypergraph(partition, k)

        context = kahypar.Context()
        config_path = os.path.join(os.path.dirname(__file__), "configs", "kahypar", f"{config}.ini")
        context.loadINIconfiguration(config_path)
        context.setK(k)
        context.setEpsilon(0.03)
        context.setSeed(seed)
        context.suppressOutput(True)

        kahypar.partition(hypergraph, context)

        blocks: defaultdict[int, list[_FactorWrapper[T]]] = defaultdict(list)
        for i in range(num_factors):
            block_id = hypergraph.blockID(i)
            blocks[block_id].append(partition.factors[i])

        return [Partition(factors=lst) for lst in blocks.values()]

    except (TrivialHypergraphError, RuntimeError) as e:
        logger.warning(
            "Hypergraph partitioning fallback: Trivial hypergraph or runtime error (%s). "
            "Switching to arbitrary splitting.",
            e,
        )
        return _arbitrary_k_split(partition.factors, k)
    except Exception:
        logger.warning(
            "Hypergraph partitioning fallback: Unexpected error. "
            "Switching to arbitrary splitting.\n%s",
            traceback.format_exc(),
        )
        return _arbitrary_k_split(partition.factors, k)


def _arbitrary_k_split(factors: list[_FactorWrapper[T]], k: int) -> list[Partition[T]]:
    """Split factors into k chunks arbitrarily."""
    k = min(k, len(factors))
    if k <= 0:
        return []

    new_partitions = []
    n = len(factors)
    for i in range(k):
        start = (i * n) // k
        end = ((i + 1) * n) // k
        if start < end:
            new_partitions.append(Partition(factors[start:end]))
    return new_partitions


def _simple_k_way_split(
    factors: list[_FactorWrapper[T]], indices: list[int], k: int
) -> list[Partition[T]]:
    """Helper for random method with fixed partitions."""
    shuffled_factors = [factors[i] for i in indices]
    return _arbitrary_k_split(shuffled_factors, k)


def _try_absorb_partition(
    victim: Partition[T],
    others: list[Partition[T]],
    max_log_size: float,
) -> Optional[list[Partition[T]]]:
    """
    Attempt to redistribute all factors from `victim` into `others`.
    Returns new partition list if successful, else None.
    """
    new_partitions = [Partition(factors=list(p.factors)) for p in others]

    for f in victim.factors:
        best_target = None
        best_cost = float("inf")

        for p in new_partitions:
            added_dims = [f.dim_of_name(name) for name in f.names if name not in p.scope]
            cost_log = sum(math.log(dim) for dim in added_dims)
            merged_log = p.log_size + cost_log
            if merged_log <= max_log_size and cost_log < best_cost:
                best_cost = cost_log
                best_target = p

        if best_target is None:
            return None  # cannot place this factor

        best_target.factors.append(f)

    return new_partitions


def _local_consolidation_search(
    partitions: list[Partition[T]],
    max_log_size: float,
) -> list[Partition[T]]:
    """
    Greedily try to remove partitions by redistributing their factors.
    """
    changed = True

    while changed:
        changed = False

        # Try smallest partitions first
        partitions = sorted(partitions, key=lambda p: p.log_size)

        for i, victim in enumerate(partitions):
            others = partitions[:i] + partitions[i + 1 :]

            if not others:
                continue

            result = _try_absorb_partition(victim, others, max_log_size)
            if result is not None:
                partitions = result
                changed = True
                break  # restart outer loop

    return partitions
