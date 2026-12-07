import torch
import torch.nn as nn
import numpy as np
from einops import reduce, rearrange

class RMSNorm(nn.Module):

    def __init__(self, d_model: int, eps: float=1e-5, device = None, dtype=None):
        super().__init__()

        self.d_model = d_model

        self.weight = nn.Parameter(
            torch.ones(d_model, device=device, dtype=dtype)
        )

        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # x.shape := [batch_size, sequence_length, d_model]

        in_dtype  = x.dtype

        # use fp32
        x = x.to(torch.float32)  

        def  a_pow2(a: torch.Tensor):
            return torch.square(a)

        # compute a^2_{i} a.shape= [batch, seq, d_model]
        act_to_pow2 = torch.vmap(torch.vmap(torch.vmap(a_pow2)))(x)

        # reduce [batch, seq, d_model] -> [batch, seq]
        act_reduced =  reduce(
            act_to_pow2,
            "batch seq d_model -> batch seq",
            "sum"
        )

        # compute RMS(a)
        # rms_act = torch.sqrt(
        #     (1 / self.d_model) * (act_reduced + self.eps)
        # )

        rms_act = torch.sqrt(
            (1 / self.d_model) * act_reduced + self.eps
        )

        rms_act = rearrange(rms_act, "batch (seq 1) -> batch seq 1")

        # compute rmsnorm (act / rms_act) * g
        rms_norm = (x / rms_act) * self.weight

        # cast back to input dtype
        rms_norm = rms_norm.to(in_dtype)

        return rms_norm


