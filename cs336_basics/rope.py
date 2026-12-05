import torch
import torch.nn as nn
import numpy as np
from einops import einsum, rearrange

class RoPE(nn.Module):

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None):
        """
        Args:
            theta(float): Base frequency for RoPE
            d_k (int): dimension of query and key vectors
            max_seq_len(int): Maximum sequence length that will be input
            device (torch.device): Device to store the buffer on
        """
        super().__init__()

        self.theta = theta
        self.d_k = d_k


        # compute rotation angle
        def _get_angle(token_position, k):
            # shift k by 1 [0, 1,  ..., dk/2] -> [1, 2, ..., dk_2]
            k_math = k + 1 

            g1 = (2 * k_math - 2) / d_k

            angle = token_position / (theta ** g1)

            return angle

        # initialize tokens
        tok_postions = torch.arange(max_seq_len, dtype=torch.long, device=device) 

        # initial k (index of pairs[ (q0, q1), ..., (q_{d/2 - 1}, q_{d/2})])
        k = torch.arange(d_k // 2, dtype=torch.long, device=device)

        # for each token_position q^{i} compute all k_values
        vect_k = torch.vmap(_get_angle, in_dims=(None, 0))
        vect_tok = torch.vmap(vect_k, in_dims=(0, None))

        # compute angles \forall q_{i, kj} pairs
        all_angles = vect_tok(tok_postions, k)

        # compute the cosine
        cos_theta = torch.cos(all_angles)
        sin_theta = torch.sin(all_angles)

        # register the cosine and sine features
        self.register_buffer("cos_ik", cos_theta, persistent=False)
        self.register_buffer("sin_ik", sin_theta, persistent=False)

        # store 2D vector indices
        self.register_buffer("k", k,persistent=False) 

        self.device = device


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): input Tensor of shape (..., seq_len, d_k)
            token_positions (torch.Tensor): token positions of shape (..., seq_len)
        """

        # input x.shape = (..., seq_len, d_k)

        # Compute Rotatary matrix for (i, k) pair
        def get_Rik(i: torch.Tensor, k: torch.Tensor):
            # i -> Token position
            # k -> 2D vector index
            cos_ik = self.cos_ik[i, k]
            sin_ik = self.sin_ik[i, k]

            # construct row entries of R_ik
            row_1 = torch.stack([cos_ik, -sin_ik])
            row_2 = torch.stack([sin_ik, cos_ik])

            # construct Rotatry matrix
            R_ik = torch.stack([row_1, row_2]).to(self.device)

            return R_ik

        # vectorize computation across all k [0, 1, 2, ..., d_k/2]
        vect_Rik = torch.vmap(get_Rik, in_dims=(None, 0))

        # vectorize computatoin across all token_positions [0, 1, 2, ..., seq_len]
        vect_Ri = torch.vmap(vect_Rik, in_dims=(0, None))

        # builds a full Rotatry matrix for [seq_len, d_k]
        def make_block_diag(all_RoPE: torch.Tensor):
            return torch.block_diag(*all_RoPE.unbind(0))

        # reduces (seq_len dk/2 dk/2 -> seq_len d_k)
        vect_make_diag = torch.vmap(make_block_diag)

        def get_R_once(token_positions: torch.Tensor):
            return vect_make_diag(
                vect_Ri(token_positions, self.k)
            )

        # handle 1D token positions
        if token_positions.ndim  == 1:
            token_positions = rearrange(
                token_positions,
                "seq_len -> 1 seq_len"
            )


        get_full_R_matrix = torch.vmap(get_R_once, in_dims=(0))

        ## Rotatry matrix shape -> (..., seq_len, d_k, d_k)
        R = get_full_R_matrix(token_positions)



        # compute RoPE(x)
        rope_x = einsum(
            R,
            x,
            "... seq_len d_out d_k, ... seq_len d_k -> ... seq_len d_out"
        )

        return rope_x


if __name__ == "__main__":
    from einops import repeat

    rope = RoPE(
        theta=10_000.00,
        d_k = 8,
        max_seq_len= 10
    )

    token_positions = torch.arange(10, dtype=torch.long)
    x = torch.randn(2, 10, 8)

    token_positions = repeat(token_positions, "seq -> batch seq", batch=2)
    rope_x = rope(x, token_positions)

    print(f"{x.shape= }")
    print(token_positions.shape)
    print(f"{rope_x.shape= }")



        



        
