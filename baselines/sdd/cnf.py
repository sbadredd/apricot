import glob
import logging
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class CNF:
    """
    A formula in Conjunctive Normal Form
    with (probabilistic) weights on the variables.
    """

    def __init__(
        self, clauses: list, params: torch.Tensor, binary_vars: list, nb_vars: int
    ) -> None:
        if not isinstance(clauses, list):
            clauses = list(clauses)
        assert torch.is_tensor(params), "params must be a tensor"

        self.clauses = clauses
        self.params = params
        self.binary_vars = binary_vars
        self.nb_vars = nb_vars
        self.compute_weights()  # (nb_vars, 2)

    def nb_params(self):
        return len(self.params)

    def nb_clauses(self):
        return len(self.clauses)

    def __str__(self) -> str:
        return f"CNF(nb_vars={self.nb_vars}, nb_clauses={self.nb_clauses()})"

    def get_grads(self):
        return self.params.grad.data

    def get_binary_weights(self):
        return self.weights[self.binary_vars, :]

    def var_to_param(self, var):
        try:
            return self.binary_vars.index(abs(var) - 1)
        except ValueError:
            return None

    def clause_iterator(self):
        for clause in self.clauses:
            yield self.get_lit_weights(clause)

    def get_lit_weights(self, lits):
        vrs = tuple(abs(lit) - 1 for lit in lits)
        pos = tuple(int(lit > 0) for lit in lits)
        return self.weights[vrs, pos]

    def partially_weighted(self):
        return self.nb_params() < self.nb_vars

    @classmethod
    def from_dimacs(self, file_path: str):
        instance = cnf_file_parse(file_path)
        weights_dict = instance["weights"]
        if not weights_dict:
            logger.info("CNF has no weights, assuming uniform weights...")
            # set a weight of 0.5 for all variables
            nb_vars = instance["num_variables"]
            weights_dict = {i: 0.5 for i in range(-nb_vars, nb_vars + 1) if i != 0}
        _validate_weights(weights_dict)
        params = _get_params(instance)
        return CNF(instance["clauses"], *params)

    def compute_weights(self):
        self.weights = torch.zeros(self.nb_vars, 2, dtype=torch.float64)
        self.weights[:] = torch.tensor(0.5, dtype=torch.float64).log()
        self.weights[self.binary_vars, 1] = F.logsigmoid(self.params)
        self.weights[self.binary_vars, 0] = F.logsigmoid(-self.params)


def _get_params(instance):
    nb_vars = instance["num_variables"]
    weights_dict = instance["weights"]

    # detect binary variables
    binary_vars = []
    for k in weights_dict.keys():
        if k < 0:
            continue
        if weights_dict[k] + weights_dict[-k] == 1:
            binary_vars.append(k)
        else:  # unweighted
            assert weights_dict[k] == 1 and weights_dict[-k] == 1, (
                f"Invalid weights: {weights_dict[k]}, {weights_dict[-k]}"
            )

    params = torch.tensor([weights_dict[k] for k in binary_vars], dtype=torch.float64)
    params = torch.logit(params, eps=1e-99)
    params.requires_grad = True

    binary_vars = [k - 1 for k in binary_vars]
    return params, binary_vars, nb_vars


def _validate_weights(weights_dict):
    assert weights_dict, "No weights found..."
    for weight in weights_dict.values():
        assert 0 <= weight <= 1, f"Invalid weight: {weight}"


def instance_path_iterator(problem_set: str):
    yield from sorted(glob.glob(f"data/{problem_set}/*cnf"))


def cnf_instance_iterator(problem_set: str = "**", only_solved: bool = True):
    for path in instance_path_iterator(problem_set):
        print("Loading", path)
        name = "/".join(path.split("/")[-2:])

        if only_solved and not os.path.exists(f"results/{name}/exact.pt"):
            print("-> Not solved, skipping")
            continue

        try:
            yield name, CNF.from_dimacs(path)
        except AssertionError as e:
            print("Loading error:", e)
            # os.remove(path)
            continue


def cnf_file_parse(fname):
    """From quimb: Parse a DIMACS style 'cnf' file into a list of clauses, and possibly a
    dictionary of weights. The weights, if present, can be specified either as:

        - (CACHET format): a line per weight like ``w {signed_var} {weight}``,
          where ``signed_var`` is an integer whose sign specifies the sign of
          the weight being set.
        - (MC2021 competition format): the same as above, but with each line
          specified as ``c p weight {signed_var} {weight}``.
        - (MINIC2D format): a single line of the form
          ``c weights {wp_1} {wm_1} {wp_2} {wm_2}... ``,   where ``wp_i`` and
          ``wn_i`` are the positive and negative weights for variable ``i``.
          Weights specified this way are overriden by the previous two formats.

    Parameters
    ----------
    fname : str
        Path to a '.cnf' or '.wcnf' file.

    Returns
    -------
    instance : dict
    """
    clauses = []
    weights = {}
    k = float("-inf")

    with open(fname, "r") as f:
        for line in f:
            args = line.split()

            # ignore empty lines, other comments and info line
            if (not args) or (args == ["0"]) or (args[0][0] in "c%"):
                continue

            # global info, just record
            if args[0] == "p":
                # args[1] specifies task
                num_variables = int(args[2])
                num_clauses = int(args[3])
                continue

            if args[:2] == ["c", "weights"]:
                # MINIC2D weight format, all variable weights specified in
                # pairs, on a single line
                for v, (wp, wm) in enumerate(zip(args[2::2], args[3::2])):
                    weights[-(v + 1)] = float(wm)
                    weights[+(v + 1)] = float(wp)
                continue

            # translate mc2021 style weight to normal
            if args[:3] == ["c", "p", "weight"]:
                args = ("w", *args[3:5])

            if args[0] == "w":
                # CACHET / MCC weight format, each weight a separate line, and
                # only the positive or negative weight is specified
                sgn_var, w = args[1:]

                if w == "-1":
                    # equal weighting as (1, 1): can ignore
                    continue

                weights[int(sgn_var)] = float(w)
                continue

            # clause tensor, drop last '0' (endline marker) and empty strings
            if args[-1] != "0":
                raise ValueError(f"Invalid clause: {line}")

            clause = tuple(map(int, filter(None, args[:-1])))
            k = max(k, len(clause))
            clauses.append(clause)

    return {
        "num_variables": num_variables,
        "num_clauses": num_clauses,
        "clauses": clauses,
        "weights": weights,
        "k": k,
    }
