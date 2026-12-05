import torch
import torch.nn as nn
from einops import einsum

class SiLU(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # SiLU := x * (x / (1 + e^{-x}))
        return x * torch.sigmoid(x)


class GLU(nn.Module):

    def __init__(self, d_model: int, d_ff: int,  device=None, dtype=None):

        super().__init__()


        self.w1_weight = nn.Parameter(
            torch.randn(d_ff, d_model, dtype=dtype, device=device)
        )

        self.w3_weight = nn.Parameter(
            torch.randn(d_ff, d_model, dtype=dtype, device=device)
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:

        g1 = torch.sigmoid(
            einsum(
                self.w1_weight,
                x,
                "d_ff d_model, ... d_model -> ... d_ff"
            )
        )
        g2 = einsum(
            self.w3_weight, 
            x, 
            "d_ff d_model, ... d_model -> ... d_ff"
        )

        return g1 * g2

class SwiGLU(nn.Module):

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):

        super().__init__()

        # initialization of weights
        self.w1_weight = nn.Parameter(
            torch.randn(d_ff, d_model, dtype=dtype, device=device)
        )
        
        self.w3_weight = nn.Parameter(
            torch.randn(d_ff, d_model, dtype=dtype, device=device)
        )

        self.w2_weight = nn.Parameter(
            torch.randn(d_model, d_ff, dtype=dtype, device=device)
        )

        # initialize the SiLU
        self.SiLU = SiLU()



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # W_2(SiLU(W_1 x) * W_3 x)

        g1 = self.SiLU(
            einsum(
                self.w1_weight,
                x,
                "d_ff d_model, ... d_model  -> ... d_ff"
            )
        )

        g2 = einsum(
            self.w3_weight,
            x,
            "d_ff d_model, ... d_model -> ... d_ff"
        )

        pointwise_g = g1 * g2

        swiglu_out = einsum(
            self.w2_weight,
            pointwise_g,
            "d_model d_ff, ... d_ff -> ... d_model"
        )

        return swiglu_out
    

if __name__ == "__main__":
    swigule = SwiGLU(d_model=256, d_ff = round((8/3 * 256) / 64) * 64 )

    state = swigule.state_dict()

    for k, v in state.items():
        print(k, v, v.shape)


