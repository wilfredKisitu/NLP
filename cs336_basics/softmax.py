import torch
import torch.nn as nn
from einops import reduce


def softmax(v: torch.Tensor, i: int):

    # v -> input
    # i -> dimension

    max = reduce(
        v,
        "... d_k -> ... 1",
        "max"
    )

    v_shifted = v - max

    exp_v = torch.exp(v_shifted)
    sum_v = torch.sum(exp_v, dim=i, keepdim=True)

    return exp_v / sum_v





