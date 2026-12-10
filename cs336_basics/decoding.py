import torch
from cs336_basics import softmax
from einops import rearrange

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


def decoding(
        input_tokens: list,
        transformer_lm: torch.nn.Module,
        max_generated_toks: int,
        temperature: float = 0.8,
        top_p: float = 0.9,
        context_length: int= 32,
        device=None
):
    # get length
    n = len(input_tokens)

    new_toks = input_tokens
    if n > context_length:
        new_toks = input_tokens[-context_length:]

    # format tokens
    token_t = torch.tensor(new_toks, dtype=torch.long, device=device)

    # include batch dimension
    token_t = rearrange(
        token_t,
        'seq -> 1 seq'
    )

    # define end of text token
    end_of_text = 256
    current_tok = token_t[:, -1]


    tok_count = 0
    all_tokens = []

    # add all input tokens to all_tokens
    all_tokens.extend(input_tokens)

    with torch.no_grad():
        # configure model to evaluations model
        transformer_lm.to(device= device)
        transformer_lm.eval()

        while current_tok != end_of_text and tok_count != max_generated_toks:

            # run forward pass and get last vocab
            logits = transformer_lm(token_t)[:, -1, :]

            # use nucleus sampling to get next token
            next_token = nucleus_sampling(
                logits= logits,
                temperature= temperature,
                top_p= top_p
            )

            # append new token to token_t
            token_t = torch.cat([token_t, next_token], dim=-1)[:, -context_length:]

            # update states
            current_tok = next_token.item()
            tok_count += 1
            all_tokens.append(current_tok)

    # return decoded tokens
    return all_tokens

    

# Usage
if __name__ == "__main__":

    from cs336_basics import Tokenizer, TransformerLM, AdamW, load_checkpoint
    from pathlib import Path
    import os
    from einops import rearrange


    root = Path('/home/wilfred130/data')

    file_path = os.path.join(root, 'tinystories_eot')
    merges_path = os.path.join(root, 'tokenizer/merges.pkl')
    vocab_path = os.path.join(root, 'tokenizer/vocab.pkl')

    tokenizer = Tokenizer.from_files(
        vocab_filepath=  vocab_path,
        merges_filepath=merges_path
    )

    # user-prompt
    sample_text = "Lily, a kind girl who loved helping others, met a sad, hungry old lady and ran home to get her food."
    toks = tokenizer.encode(sample_text)

    
    checkpoints= "/home/wilfred130/data/checkpoints_step_500.pt"

    # create model architecture
    transformer_lm = TransformerLM(
        d_model=128,
        num_heads=8,
        d_ff=320,
        num_layers=16,
        context_length=128,
        theta=10_000,
        vocab_size=10_000,
    )
    # create optimizer
    optimizer = AdamW(transformer_lm.parameters())

    # load states
    load_checkpoint(
        src=checkpoints, 
        model=transformer_lm, 
        optimizer=optimizer
    )


    all_tokens = decoding(
        input_tokens= toks,
        transformer_lm= transformer_lm,
        max_generated_toks= 1_024,
        temperature= 0.8,
        top_p=0.9,
        context_length=128
    )


    ## decode text
    completed_text = tokenizer.decode(all_tokens)

    # print generated text
    print("Reponse: ")
    print(completed_text)

     



    

    




    


