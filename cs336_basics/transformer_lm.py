import torch
import torch.nn as nn
from cs336_basics import TransformerBlock, Linear, softmax, RMSNorm, Embedding

class TransformerLM(nn.Module):

    def __init__(
            self, 
            d_model: int,
            num_heads: int,
            d_ff: int,
            vocab_size: int,
            context_length: int,
            num_layers: int,
            theta: float | None = None,
            max_seq_len: int | None = None,
            device = None,
            dtype = None,
            eps: float = 1e-5
    ) -> None:

        super().__init__()

        # initialize token_embedding
        self.token_embedding = Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            device=device, 
            dtype= dtype
        )

        # Initialize Transformers
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                d_ff= d_ff,

                num_heads= num_heads,
                theta= theta,
                max_seq_len=max_seq_len,
                eps=eps,
                device=device,
                dtype=dtype
            )

            for _ in range(num_layers)
        ])

        ## initialize the rnms norm
        self.rmsnorm = RMSNorm(
            d_model= d_model,
            eps=eps,
            device=device,
            dtype=dtype
        )

        ## initialize the Linear Embedding
        ## investigation dimension of linear layer
        self.linear = Linear(
            
        )
