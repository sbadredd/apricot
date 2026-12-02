import torch
from symtt import tt_svd
from symtt.symbolic import SymTensor, SymTT

from apricot.wmc import tt_mc


def test_multiply_factors():
    A_DIM = 4
    B_DIM = 5
    C_DIM = 6
    D_DIM = 2
    E_DIM = 3

    x1 = torch.testing.make_tensor((A_DIM, B_DIM), dtype=torch.bool, device="cpu")
    f1 = SymTensor(x1, ["a", "b"])
    tt, _ = tt_svd(x1.float())
    ftt1 = SymTT(tt, ["a", "b"])

    x2 = torch.testing.make_tensor((B_DIM, C_DIM, D_DIM), dtype=torch.bool, device="cpu")
    f2 = SymTensor(x2, ["b", "c", "d"])
    tt, _ = tt_svd(x2.float())
    ftt2 = SymTT(tt, ["b", "c", "d"])

    x3 = torch.testing.make_tensor((C_DIM, D_DIM, E_DIM), dtype=torch.bool, device="cpu")
    f3 = SymTensor(x3, ["c", "d", "e"])
    tt, _ = tt_svd(x3.float())
    ftt3 = SymTT(tt, ["c", "d", "e"])

    exact_result = (f1 * f2 * f3).marginalize()
    tt_result = tt_mc([ftt1, ftt2, ftt3])
    # assert that they are close within a tolerance epsilon
    eps = 1.0
    assert abs(exact_result - tt_result) < eps
