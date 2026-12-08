import math

def get_FLOPS(
        vocab_size: int,
        context_length: int,
        num_layers,
        d_model: int,
        num_heads: int,
        d_ff: int
):
    # building alias
    B = 1
    C = context_length
    d_m = d_model
    N = num_layers
    V = vocab_size


    h = num_heads # not applicable for now

    return (
        N * (
            8 * B * C * d_m**2 + 4 * B * (C**2) * d_m + 6 * B * C * d_m * d_ff
        ) + 2 * B * C * d_m * V
    )

def get_Parameters(
        d_model: int,
        d_ff: int,
        vocab_size: int,
        num_layers: int
):
    # create alias
    N = num_layers
    d_m = d_model
    V = vocab_size

    return (
        N * (4 * d_m **2 + 3 * d_m * d_ff + 2 * d_m) + d_m + 2 * V * d_m
    )


def get_static_memory(
        d_model: int,
        d_ff: int,
        vocab_size: int,
        num_layers: int
):
    # create alias
    d_m = d_model
    V = vocab_size
    N = num_layers
    scale = 4  #  (p, g, m , v), p = parameters, g= gradients, m= 1st, v= 2nd moment
    
    return (
        scale * (
            N * (4 * d_m**2 + 2 * d_m + 3 * d_ff * d_m) + d_m + 2 * V * d_m
        )
    ) 

def get_activations(
        d_model: int,
        batch: int,
        context_length: int,
        d_ff: int,
        num_layers: int,
        vocab_size: int,
):
    # create alias
    d_m = d_model
    B = batch
    C = context_length
    N = num_layers
    V = vocab_size
   

    return (
        N * (5 * B * C * d_m + 2 * B * C**2 + 2 * B * C * d_m + 3 * B * C * d_ff + B * C * d_m) \
        + B  * C * d_m + 2 * B * C * V
    )


def get_memory(
        d_model: int,
        d_ff: int,
        vocab_size: int,
        num_layers: int,
        batch_size: int,
        context_length: int,
        num_heads: int
):
    static_params = get_static_memory(d_model, d_ff, vocab_size, num_layers)
    activations = get_activations(
        d_model, batch_size, 
        context_length, 
        d_ff, num_layers, 
        vocab_size
    )

    tot_params = static_params + activations
    tot_memory = 4 * tot_params

    return tot_memory

def get_batch_size(
        d_model: int,
        d_ff: int,
        vocab_size: int,
        num_layers: int,
        context_length: int,
        num_heads: int,
        memory: int
):
    static_params = get_static_memory(d_model, d_ff, vocab_size, num_layers)

    # compute activation memory
    activation = get_activations(d_model, 1, context_length, d_ff, num_layers, vocab_size)

    tot_params = static_params + activation
    required_mem = tot_params * 4 

    return math.floor(memory / required_mem)

def gpt_flops(
        d_model: int,
        d_ff: int,
        num_layers: int,
        num_heads: int,
        vocab_size: int,
        context_length: int,
        batch_size: int
):
    static_params = get_static_memory(d_model, d_ff, vocab_size, num_layers)

    forward_flops = 2 * static_params * (batch_size * context_length)
    backward_flops = 4 * static_params  * (batch_size * context_length)

    return forward_flops + backward_flops



def test():

    tot_FLOPs = get_FLOPS(
        vocab_size=50_257,
        context_length=1_024,
        num_layers=48,
        d_model=1_600,
        num_heads= 25,
        d_ff= 4_288
    )

    tot_params = get_Parameters(
        vocab_size=50_257,
        d_ff= 4_288,
        d_model=1_600,
        num_layers=48  
    )

    tot_FLOPS_GPT2_small = get_FLOPS(
        num_layers=12,
        d_model= 768,
        num_heads=12,
        vocab_size=50_257,
        d_ff = round((8/3 * 768) / 64) * 64,
        context_length=1_024
    )

    tot_params_GPT2_small= get_Parameters(
        vocab_size=50_257,
        d_ff= round((8/3 * 768) / 64) * 64,
        num_layers=12,
        d_model= 768
    )

    tot_FLOPS_GPT2_large = get_FLOPS(
        num_layers=36,
        d_model= 1280,
        num_heads=12,
        vocab_size=50_257,
        d_ff = round((8/3 * 1280) / 64) * 64,
        context_length=1_024
    )

    tot_params_GPT2_large= get_Parameters(
        vocab_size=50_257,
        d_ff= round((8/3 * 1_280) / 64) * 64,
        num_layers=36,
        d_model= 1_280
    )   

    tot_FLOPS_GPT2_large_c = get_FLOPS(
        num_layers=36,
        d_model= 1280,
        num_heads=12,
        vocab_size=50_257,
        d_ff = round((8/3 * 1280) / 64) * 64,
        context_length=16_384
    )
    


    print(f'Total Flops (GPT-2 XL) {tot_FLOPs:.6e}')
    print(f'Total Trainable parameters (GPT2-XL) {tot_params:.6e}')
    print(f'Total Memory (GPT2 -XL)= {tot_params * 32:.6e} bytes')

    print(f"\nTotal Flops (GPT2 Small) {tot_FLOPS_GPT2_small:.6e}")
    print(f'Toatl Trainable parameters (GPT2 Small): {tot_params_GPT2_small:.6e}')
    print(f'Total Memory (GPT2 Small) {tot_params_GPT2_small * 32:.6e}')

    print(f"\nTotal Flops (GPT2 Large) {tot_FLOPS_GPT2_large:.6e}")
    print(f'Toatl Trainable parameters (GPT2 Large): {tot_params_GPT2_large:.6e}')
    print(f'Total Memory (GPT2 Large) {tot_params_GPT2_large * 32:.6e}')
    print(f'Total FLOPs (GPT2 Large C=16_384) {tot_FLOPS_GPT2_large_c:.6e}')

    # total memory of GPT-2 XL

    gpt_2_xl = get_memory(
        vocab_size=50_257,
        context_length=1_024,
        num_layers=48,
        d_model=1_600,
        num_heads= 25,
        d_ff= 4_288,
        batch_size=5
    )

    gpt_2_small = get_memory(
        num_layers=12,
        d_model= 768,
        num_heads=12,
        vocab_size=50_257,
        d_ff = round((8/3 * 768) / 64) * 64,
        context_length=1_024,
        batch_size=5
    )

    gpt_2_large = get_memory(
        num_layers=36,
        d_model= 1280,
        num_heads=12,
        vocab_size=50_257,
        d_ff = round((8/3 * 1280) / 64) * 64,
        context_length=1_024,
        batch_size=2
    )

    batch_size_large_80 = get_batch_size(
        num_layers=36,
        d_model= 1280,
        num_heads=12,
        vocab_size=50_257,
        d_ff = round((8/3 * 1280) / 64) * 64,
        context_length=1_024,
        memory= 80e9
    )

    batch_size_xl_80 = get_batch_size(
        vocab_size=50_257,
        context_length=1_024,
        num_layers=48,
        d_model=1_600,
        num_heads= 25,
        d_ff= 4_288,
        memory=80e9
    )

    batch_size_small_80 = get_batch_size(
        num_layers=12,
        d_model= 768,
        num_heads=12,
        vocab_size=50_257,
        d_ff = round((8/3 * 768) / 64) * 64,
        context_length=1_024,
        memory=80e9       
    )


    print(f"\nInvestigating the memory footprint for GPT Variants for 2 batch")
    print(f"Memory for GPT2 (Small) {gpt_2_small:6e}")
    print(f"Memory for GPT2 (Large) {gpt_2_large:6e}")
    print(f"Memory for GPT2 (XL) {gpt_2_xl:6e}")

    print("\nInvestigating Batch size required to train GPT variants on 80GB")
    print(f"Max Batches for GPT2 (Small) on 80GB = {batch_size_small_80} batches")
    print(f"Max Batches for GPT2 (Large) on 80GB = {batch_size_large_80} batches")
    print(f"Max Batches for GPT2 (XL) on 80GB = {batch_size_xl_80}  batches")

if __name__ == "__main__":
    test()