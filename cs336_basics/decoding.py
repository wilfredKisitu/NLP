import torch
from cs336_basics import softmax


def nucleus_sampling(
        logits: torch.Tensor, 
        temperature: float, 
        top_p: float
) -> torch.Tensor:
    """
    Args:
        logits (Tensor): last vocabulary in logits matrix [seq, vocab_size]
        temperature (float): rescalar for softmax probabiliites
        top_k (int): number of top tokens to consider in nucleus sampling
    """

    # compute probs
    probs = softmax(
        v= logits / temperature,
        i = -1
    )

    # sort prob
    idx = torch.argsort(probs, dim=-1, descending=True)
    sorted_prob = torch.gather(probs, dim=-1, index= idx)

    # compute cumulative sums
    cum_prob = torch.cumsum(sorted_prob, dim=-1)

    # build mask
    mask = cum_prob > top_p

    # create a shift
    mask[..., 1:] = mask[...,:-1].clone()
    mask[..., 0] = False

    # zero out lower probabilities
    filtered_prob = sorted_prob.masked_fill(mask, 0.0)


    # normalize the prob
    new_prob = filtered_prob / (torch.sum(filtered_prob, dim=-1, keepdim=True)) 

    # sample from prob
    sampled_idx = torch.multinomial(new_prob, num_samples=1)

    next_token = torch.gather(idx, dim=-1, index=sampled_idx)

    return next_token


if __name__ == "__main__":

    context_length = 8
    vocab_size = 1024

    # sample prob
    logits = torch.randn((10, context_length, vocab_size), dtype=torch.bfloat16)


    last_logits = logits[:, -1, :]

    next_tokens = nucleus_sampling(logits=last_logits, temperature=0.3, top_p=0.2)

    print(next_tokens)
    

    




    


