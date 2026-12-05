import torch
from einops import rearrange, einsum
import einx
import torch.nn as nn
import numpy as np


def cuda_if_available():
    return (
        torch.device("cuda") 
        if torch.cuda.is_available() else torch.device("cpu")
    )

# Batch matrix multiplication

B = 4
seqence_len = 1024
d_model = 1_000

# initalization
D = torch.randn(
    B, 
    seqence_len, 
    d_model, 
    device=cuda_if_available(), 
    dtype=torch.bfloat16
)

## initialization of A
A = torch.randn(d_model, d_model, device=cuda_if_available(), dtype=torch.bfloat16)

## multiplication using einsum
Y = einsum(D, A, "batch sequence d_in, d_out d_in -> batch sequence d_out")

Y2 = einsum(D, A, "... d_in, d_out d_in -> ... d_out")

print(f"{Y.shape= }")
print(f"{Y2.shape= }")

# Broadcast operation with rearrange
images = torch.randn(64, 128, 128, 3)  # (batch, height, width, channel)
dim_by = torch.linspace(start=0.0, end=1.0, steps=10)

print(f"{images.shape= }, {dim_by.shape= }")

## Reshape and multiply
dim_value = rearrange(dim_by, "dim_value -> 1 dim_value 1 1 1")
image_arr = rearrange(images, "b height width channel -> b 1 height width channel")
print(f"{dim_value.shape= }, {image_arr.shape= }")
dimmed_image= image_arr * dim_value

print(f"{dimmed_image.shape= }")

# using einsum
dimmed_image2 = einsum(
    images, dim_by,
    "batch height width channel, dim_value -> batch dim_value height width channel"
)

print(f"{dimmed_image2.shape= }")

## pixel mixing 
channels_last = torch.randn(64, 32, 32, 3)  # (batch, height, width, channel)
B = torch.randn(32 * 32, 32 * 32)

print(f"{channels_last.shape= }, {B.shape= }")

## rearrange an image tensor for mixing across all picesl
channels_last_flat = channels_last.view(
    -1, channels_last.size(1) * channels_last.size(2), channels_last.size(3)
)
channels_first_flat = channels_last_flat.transpose(1, 2)

channels_first_flat_transformed = channels_first_flat @ B.T
channels_last_flat_transformed = channels_first_flat_transformed.transpose(1, 2)
channels_last_transformed = channels_last_flat_transformed.view(*channels_last.shape)

print(f"{channels_last_flat.shape= }")
print(f"{channels_first_flat.shape= }")
print(f"{channels_first_flat_transformed.shape= }")
print(f"{channels_last_flat_transformed.shape= }")
print(f"{channels_last_transformed.shape= }")

## using einops
height= width = 32

## Rearrange
channels_first = rearrange(
    channels_last, "batch height width channel -> batch channel (height width)"
)

channels_first_transformed = einsum(
    channels_first, B,
    "batch channel pixel_in, pixel_out pixel_in -> batch channel pixel_out"
)

channels_last_transformed = rearrange(
    channels_first_transformed,
    "batch channel (height width) -> batch height width channel",
    height= height, width = width
)

print("\n")
print(f"{channels_first.shape= }")
print(f"{channels_first_transformed.shape = }")
print(f"{channels_last_transformed.shape= }")

# performing transformation in a single line
height = width = 32

channels_last_transformed = einx.dot(
    "batch row_in col_in channel, (row_out col_out) (row_in col_in) -> batch row_out col_out channel",
    channels_last, B, col_in=width, col_out=width
)

print(f"{channels_last_transformed.shape= }")

## Parameter initalization
d_in, d_out = int(1024/2),  int(1024/2)
vocab_size = 256
d_model = d_out
linear_w= nn.Parameter(torch.empty(d_in, d_out, dtype=torch.bfloat16, device=cuda_if_available()))
nn.init.normal_(linear_w, mean=0, std = np.sqrt(2 / (d_in + d_out)))
linear_w= torch.clamp(linear_w, min=-3 * (2 / (d_in + d_out)), max= 3 * (2 / (d_in + d_out)))

## Embedding intialization
embedding_w = nn.Parameter(torch.empty(vocab_size, d_model, dtype=torch.bfloat16, device=cuda_if_available()))
nn.init.normal_(embedding_w, mean=0.0, std=np.sqrt(1.0))
embedding_w = torch.clamp(embedding_w, min=-3, max=3)

rms_norm = torch.ones(d_out, device=cuda_if_available(), dtype=torch.bfloat16)


print("\n")
print(f"{linear_w.shape= }")
print(f"{embedding_w.shape= }")
print(f"{rms_norm.shape= }")

## Faster initalization example
sigma = 2 / (d_out + d_in)
w = nn.Parameter(torch.empty(d_in, d_out, dtype=torch.bfloat16, device=cuda_if_available()))
nn.init.trunc_normal_(w, mean=0.0, std=np.sqrt(sigma), a= -3*sigma, b=3 * sigma)

embedding = nn.Parameter(torch.empty(vocab_size, d_out, device=cuda_if_available(), dtype= torch.bfloat16))
nn.init.trunc_normal_(embedding, mean=0.0, std=np.sqrt(1.0), a=-3, b=3)

print("\n")
print(f"{w.shape= }")
print(f"{embedding.shape= }")

# most modern transformers don't include a bias term