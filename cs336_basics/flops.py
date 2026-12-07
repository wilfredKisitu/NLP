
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

if __name__ == "__main__":
    test()