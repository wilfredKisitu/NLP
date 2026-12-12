import importlib.metadata

try:
    __version__ = importlib.metadata.version("cs336_basics")
except importlib.metadata.PackageNotFoundError:
    pass

from .embedding import Embedding
from .linear import Linear
from .pointwise_feedforward import SwiGLU
from .rmsnorm import RMSNorm
from .rope import RoPE
from .scaled_dot_product_attention import scaled_dot_product_attention 
from .tokenizer import Tokenizer
from .train_bpe import train_bpe
from .pretokenization_example import read_bytes, get_binary_IO as get_binaryIO
from .softmax import softmax
from .multihead_self_attention import MultiHeadSelfAttention
from .transformer_block import TransformerBlock
from .transformer_lm import TransformerLM
from .cross_entropy import cross_entropy
from .AdamW import AdamW
from .learning_rate_schedule import learning_rate_schedule
from .gradient_clipping import gradient_clipping
from .data_loading import data_loading
from .checkpointing import load_checkpoint, save_checkpoint
from .decoding import nucleus_sampling 
from .pretokenization_example import get_boundaries

# define what gets exported
__all__ = [
    'Embedding',
    'Linear',
    'SwiGLU',
    'RMSNorm',
    'RoPE',
    'scaled_dot_product_attention',
    'softmax',
    'Tokenizer',
    'read_bytes',
    'get_binaryIO',
    'train_bpe',
    'MultiHeadSelfAttention',
    'TransformerBlock',
    'TransformerLM',
    'cross_entropy',
    'AdamW',
    'learning_rate_schedule',
    'gradient_clipping',
    'data_loading',
    'load_checkpoint',
    'save_checkpoint',
    'nucleus_sampling',
    'get_boundaries'
]