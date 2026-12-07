import torch
from einops import rearrange

def log_conditional_prob(o_i: torch.Tensor, x_next: torch.Tensor):
    """
    Args:
        o_i: predicted logits
        x_next: index of next token
    """

    o_max, _ = torch.max(o_i, dim=-1)

    # compute shifted logits
    o_shifted = o_i - o_max

    o_exp = torch.exp(o_shifted)
    o_sum = torch.sum(o_exp, dim=-1, keepdim=True)

    # return o_exp[x_next] / o_sum
    return torch.log(o_sum) - o_shifted[x_next]

def cross_entropy_once(o: torch.Tensor, x_nexts: torch.Tensor):

    # assumptions are
    #  o [o_1, o_2, ..., o_m]
    # x_nexts [x_2, x_3, ..., x_m+1]

    def negative_log(o_i, x_next):


        return log_conditional_prob(
            o_i= o_i,
            x_next= x_next
        )

    vect_neg_log = torch.vmap(negative_log, in_dims=(0, 0))

    all_condition_prob = vect_neg_log(o, x_nexts)

    # get the length
    m = o.shape[0]

    sum_condtional_prob = torch.sum(all_condition_prob)

    return (1 / m) * sum_condtional_prob


def cross_entropy(o_batched: torch.Tensor, x_next_b):
    # working with batched cases

    # o_batched : [batch, seq, vocab]
    # x_next_b: [batch, ID]

    if o_batched.ndim < 3:
        o_batched = rearrange(
            o_batched,
            'seq vocab -> 1 seq vocab'
        )

        x_next_b = rearrange(
            x_next_b,
            'toks -> 1  toks'
        )

    vect_cross_entropy_once = torch.vmap(
        cross_entropy_once,
        in_dims= (0, 0)
    )

    # get the batch dimension
    D = o_batched.shape[0]


    return (1 / D) * torch.sum(
        vect_cross_entropy_once(o_batched, x_next_b)
    )


if __name__ == "__main__":
    from einops import rearrange, repeat

    sample = torch.linspace(0., 1.0, steps=5)
    sample = sample / torch.sum(sample)

    sample = rearrange(
        sample,
        'v -> 1 v'
    )
    sample = repeat(
        sample,
        '1 v -> 5 v'
    )

    ## batch sample

    sample = rearrange(
        sample,
        '... v -> 1 ... v'
    )

    sample = repeat(
        sample,
        '1 ... -> 10 ...'
    )

    x_nexts = torch.arange(0, 5, step=1, dtype=torch.long).unsqueeze(0)

    x_nexts = repeat(
        x_nexts,
        '1 ... -> 10 ...'
    )


    # print(f"{sample.shape= }")
    # print(f"{x_nexts.shape= }")

    print(f"{x_nexts.shape= }")
    print(f"{sample.shape= }")

    loss = cross_entropy_once(sample, x_nexts)

    print(f"{loss= }")
    

