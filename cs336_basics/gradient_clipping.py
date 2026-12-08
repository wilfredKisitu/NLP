import numpy as np
import torch
from collections.abc import Iterable


def gradient_clipping(
        parameters: Iterable[torch.nn.Parameter],
        max_l2_norm: float,
        eps: float= 10e-6
):
    g_norm = torch.tensor(0.0)
    # computing the global norm

    for param in parameters:

        if param.grad is None:
            continue

        # compute gradient norm
        g_norm += torch.sqrt(
            torch.linalg.vector_norm(param.grad.data.flatten())
        )


    # updating the parameters
    if g_norm > max_l2_norm:

        scale = max_l2_norm / (g_norm + eps)

        # rescale parameters

        for param in parameters:

            if param.grad is None:

                continue

            # update the parameters in-place
            param.grad.data = param.grad.data * scale

    return parameters






