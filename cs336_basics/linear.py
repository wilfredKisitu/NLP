import torch
import torch.nn as nn
from einops import einsum
import numpy as np

class Linear(nn.Module):

    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()

        # initialize weights
        self.weight = nn.Parameter(
            torch.empty(
                out_features, 
                in_features, 
                device=device, 
                dtype=dtype
            )
        )

        ## compute variance 
        sigma = 2.0 / (in_features + out_features)

        ## initialize and truncate [-3 * sigma, 3 * sigma]
        nn.init.trunc_normal_(
            self.weight,
            mean=0.0, 
            std= np.sqrt(sigma), 
            a=-3 * sigma, b=3 * sigma
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        g1 = einsum(
            self.weight,
            x,
            "out_features in_features, ... in_features -> ... out_features"
        )

        return g1

if __name__ == "__main__":
    model = Linear(in_features=256, out_features=256)
    state = model.state_dict()

    print(state)