import torch
import torch.nn as nn
from einops import einsum, rearrange
import numpy as np
from .softmax import softmax


def scaled_dot_product_attention(
        Q: torch.Tensor, 
        K: torch.Tensor, 
        V: torch.Tensor,
        bool_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
    """
    Args:
        Q (torch.Tensor): queries of shape (batch_size, ..., seq_lem, d_k)
        K (torch.Tensor): keys of shape (batch_size, ..., seq_len, d_k)
        V (torch.Tensor): values of shape (batch_size, ..., seq_len, d_v)
        bool_mask (torch.Tensor): optional bool mask
    """

    # QK.T
    QK = einsum(
        Q,
        K,
        "... n d_k, ... m d_k -> ... n m"
    )

    d_k = Q.shape[-1]

    pre_softmax = QK / np.sqrt(d_k)

    # create a mask
    mask = (
        torch.ones_like(QK) if bool_mask is None else bool_mask
    )

    # Apply mask
    pre_softmax_masked = pre_softmax * mask

    # fill in -inf for pre_softmax
    pre_softmax_masked.masked_fill_(
        pre_softmax_masked == 0.0,
        float('-inf')
    )
    

    attns = einsum(
        softmax(pre_softmax_masked, i=-1),
        V,
        "... n m, ... m d_v -> ... n d_v"
    )

    return attns




