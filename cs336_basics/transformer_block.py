import torch
import torch.nn as nn
from cs336_basics import MultiHeadSelfAttention, SwiGLU, RMSNorm

class TransformerBlock(nn.Module):

    def __init__(
            self, 
            d_model: int, 
            num_heads: int, 
            d_ff: int,
            theta: float | None = None,
            max_seq_len: int | None = None,
            device= None,
            dtype = None,
            eps: float = 1e-5
        ) -> None:

        super().__init__()

        ## initialize MHA_with_rope
        self.mha = MultiHeadSelfAttention(
            d_model= d_model,
            num_heads=num_heads,
            max_seq_len= max_seq_len,
            theta=theta,
            device=device,
            dtype=dtype
        )

        ## initialize SwiGLU
        self.swiglu = SwiGLU(
            d_model= d_model,
            d_ff= d_ff,
            device=device,
            dtype= dtype
        )

        ## initialize the RMSNorm for Multi-head self attention with rope
        self.rmsnorm_mha = RMSNorm(
            d_model= d_model,
            eps= eps,
            device= device,
            dtype= dtype
        )

        # Initialize the RMSNorm for Swiglu
        self.rmsnorm_ffn = RMSNorm(
            d_model= d_model,
            eps= eps,
            device=device,
            dtype= dtype
        )

        # cache for RoPE checking
        self.theta= theta

    def forward(
            self, 
            x: torch.Tensor, 
            token_positions: torch.Tensor | None= None
        ) -> torch.Tensor:

        ## x of shape [batch seq_len d_model]

        if self.theta and token_positions is None:
            seq_len = x.shape[-2]
            token_positions = torch.arange(seq_len, device= x.device)
        

        ## compute multihead step
        y = x + self.mha(
            x = self.rmsnorm_mha(x),  # Apply RMS Norm 
            token_positions=token_positions # Applies RoPE 
        )

        ## compute SwiGLU
        block_out = y + self.swiglu(self.rmsnorm_ffn(y))

        return block_out


if __name__ == "__main__":

    transformer_blk = TransformerBlock(
        d_model= 1024,
        num_heads= 4,
        d_ff = round((8/3 * 1024) / 64) * 64,
        theta= 10_000,
        max_seq_len= 8,
    )

    state = transformer_blk.state_dict()

    for k, v in state.items():
        print(k, v)
