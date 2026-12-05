import torch
import torch.nn as nn
import numpy as np

class Embedding(nn.Module):

    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        """
        Args:
            num_embedding(int): Size of the vocabulary
            embedding_dim (int): Dimension of the embedding vectors, i.e. d_model
            device (torch.device): Device to store the parameters on
            dtype (torch.dtype): Data type of the parameters
        
        Returns:
            None
        """
        super().__init__()

        # construct embedding matrix
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=dtype, device=device)
        )

        # initialize with truncation
        nn.init.trunc_normal_(
            self.weight,
            mean=0.0, std=np.sqrt(1.0),
            a = -3.0,
            b = 3.0
        )
        self.device = device
        self.dtype = dtype

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:

        # token_ids = (batch_size, sequence_length)

        def get_id(id, vect):
            return vect[id]

        # vectorized lookup via sequence length
        vec_getId = torch.vmap(get_id, in_dims=(0, None))

        # vectorize lookup via batches
        batched_getId = torch.vmap(vec_getId, in_dims=(0, None))

        return batched_getId(token_ids, self.weight)
