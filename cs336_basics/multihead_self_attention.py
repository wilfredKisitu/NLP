import torch
import torch.nn as nn
from cs336_basics import  scaled_dot_product_attention, RoPE
import numpy as np
from einops import einsum, rearrange


class MultiHeadSelfAttention(nn.Module):

    def __init__(
            self, 
            d_model: int, 
            num_heads: int,
            max_seq_len: int | None = None,
            theta: float | None = None, 
            dtype=None, 
            device=None,
        ) -> None:
        """
        Args:
            d_model(int): Dimensionality of the Transformer block inputs
            num_heads(int): Number of heads to use in multi-head attention
        """
        super().__init__()

        d_k = d_model // num_heads
        d_v = d_k
        h = num_heads

        self.W_Q = nn.Parameter(
            torch.empty((h * d_k), d_model, dtype=dtype, device=device)
        )

        self.W_K = nn.Parameter(
            torch.empty((h * d_k, d_model), dtype=dtype, device=device)
        )

        self.W_V = nn.Parameter(
            torch.empty((h * d_v, d_model), dtype=dtype, device=device)
        )

        self.W_O = nn.Parameter(
            torch.empty((d_model, h * d_v), device=device, dtype=dtype)
        )

        # initialization with truncation
        sigma = 2 / (h * d_k + d_model)
        nn.init.trunc_normal_(
            self.W_Q,
            mean=0.0,
            std= np.sqrt(sigma),
            a= - 3 * sigma,
            b = 3 * sigma
        )

        nn.init.trunc_normal_(
            self.W_K,
            mean=0.0,
            std= np.sqrt(sigma),
            a= -3 * sigma,
            b = 3 * sigma
        )

        nn.init.trunc_normal_(
            self.W_V,
            mean= 0.0,
            std= np.sqrt(sigma),
            a= -3 * sigma,
            b = 3 * sigma
        )

        nn.init.trunc_normal_(
            self.W_O,
            mean=0.0,
            std= np.sqrt(sigma),
            a = -3 * sigma,
            b = 3 * sigma
        )

        ## cache dimensions
        self.d_k = d_k
        self.d_v = d_v
        self.d_model = d_model
        self.h = h

        # Optionally create RoPE
        if theta and max_seq_len:
            self.rope = RoPE(
                d_k= d_k,
                max_seq_len=max_seq_len,
                theta= theta,
                device = device,
                dtype= dtype
            )
        ## cache rope parameters
        self.theta = theta
        self.max_seq_len = max_seq_len



    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # shape of x = [..., seq_len, d_model]

        # compute mask
        b = x.shape[0]
        seq_len = x.shape[1]

        # compute Q, K, V
        Q = einsum(
            self.W_Q,
            x,
            "hd_k d_model, ... seq_len d_model -> ... seq_len hd_k"
        )

        K = einsum(
            self.W_K,
            x,
            "hd_k d_model, ... seq_len d_model -> ... seq_len hd_k"
        )

        V = einsum(
            self.W_V,
            x,
            "hd_v d_model, ... seq_len d_model -> ... seq_len hd_v"
        )


        ## split Q, K, V into heads
        Q_heads = rearrange(
            Q,
            "... seq_len (h d_k) -> ... h seq_len d_k",
            h = self.h, d_k= self.d_k
        )

        K_heads = rearrange(
            K,
            "... seq_len (h d_k) -> ... h seq_len d_k",
            h = self.h, d_k = self.d_k
        )

        V_heads = rearrange(
            V,
            "... seq_len (h d_v) -> ... h seq_len d_v",
            h = self.h, d_v = self.d_v
        )

        # apply rope to Q_heads and V_heads
        if token_positions is not None:
            Q_heads = self.rope(Q_heads, token_positions)
            K_heads = self.rope(K_heads, token_positions)

        
        # compute causal mask
        mask = torch.tril(
            torch.ones(
                (b, self.h, seq_len, seq_len), 
                device=Q.device, 
                dtype=Q.dtype
            )
        )

        # compute attention weights
        attn_weights = scaled_dot_product_attention(
            Q= Q_heads,
            K = K_heads,
            V = V_heads,
            bool_mask=mask
        )


        attn_weights = rearrange(
            attn_weights,
            "... h seq_len d_k -> ... seq_len (h d_k)",
            h = self.h, d_k= self.d_k
        )

        multi_head_attn = einsum(
            self.W_O,
            attn_weights,
            "d_model hd_v, ... hd_v -> ... d_model",
        )


        # compute self attention
        return multi_head_attn
        

if __name__ == "__main__":

    multi_head_attn = MultiHeadSelfAttention(
        d_model=64,
        num_heads=4
    )
    x = torch.randn(2, 8, 64)
    mha_x = multi_head_attn(x)
    print(f"{x.shape= }")
    print(f"{mha_x.shape = }")

    state = multi_head_attn.state_dict()

    for k,v in state.items():
        print(k, v)
