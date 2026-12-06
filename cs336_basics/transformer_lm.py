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
                max_seq_len=context_length,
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
            in_features=d_model,
            out_features=vocab_size,
            device=device,
            dtype= dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.token_embedding(x)
        for layer in self.transformer_blocks:
            x = layer(x)

        x = self.rmsnorm(x)
        x = self.linear(x)

        # return softmax(x, i=1)
        return x


if __name__ == "__main__":

    transformer_lm = TransformerLM(
        d_model=256,
        num_heads=2,
        d_ff = round((8/3 * 256) / 64) * 64,
        vocab_size= 256,
        context_length=8,
        num_layers=1,
        theta=10_000,   
    )

    state = transformer_lm.state_dict()

    for k, v in state.items():
        print(k, v)

    

        

