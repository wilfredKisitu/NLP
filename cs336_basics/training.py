import os
from typing import BinaryIO, IO
import argparse
import torch
from cs336_basics import TransformerLM, AdamW, cross_entropy, data_loading
from cs336_basics import learning_rate_schedule, save_checkpoint, gradient_clipping
import numpy as np
import wandb
import time


def train_routine(
        d_model: int,  
        num_heads: int,
        vocab_size: int,
        d_ff: int,
        context_lenght: int,
        num_layers: int,
        train_src: os.PathLike | BinaryIO | IO[bytes],
        validation_src: os.PathLike | BinaryIO | IO[bytes],
        save_checkpoints: os.PathLike | BinaryIO | IO[bytes],
        theta: float | None = None,   # RoPE base frequency
        device: str | None = None,    # device to store tensors
        dtype = None,  
        eps: float = 1e-5,  # constant for numerical stability
        betas: tuple[float, float] = (0.9, 0.990),  # control m, v updates
        optimizer_eps: float = 1e-8,  # numerical stability in Adam
        weight_decay: float= 1e-3,  # decay
        train_iters: int = 5,
        batch_size: int= 2,
        max_learning_rate: float = 1e-2,
        min_learning_rate: float = 1e-3,
        warmup_iterations: int = 2,
        checkpoint_after: int = 2,
        verbose_after: int = 1,
        max_l2_norm: float = 1.0
):
    # build model
    transformer_lm = TransformerLM(
        d_model= d_model,
        num_heads= num_heads,
        d_ff= d_ff,
        vocab_size= vocab_size,
        context_length= context_lenght,
        num_layers= num_layers,
        theta= theta,
        device= device,
        dtype= dtype,
        eps= eps
    )

    # move transformer_lm to device
    transformer_lm = transformer_lm.to(device)

    # Initialize optimizer
    optimizer = AdamW(
        params= transformer_lm.parameters(),
        lr= max_learning_rate, # start at maximum learning rate
        betas= betas,
        eps=optimizer_eps,
        weight_decay=weight_decay
    )

    # Map train & validation toks to virtual memory
    train_dataset = np.memmap(
        filename=train_src, 
        dtype= np.uint16, 
        mode="r"
    )

    validation_dataset = np.memmap(
        filename=validation_src, 
        dtype=np.uint16, 
        mode="r"
    )


    # model history
    train_history = []
    validation_history = []

    # initialize wandb logging
    run = wandb.init(
        entity="wilfred130-busitema-university",
        project="lm-from-scratch",
        config= {
            "d_model": d_model,
            "d_ff": d_ff,
            "num_heads": num_heads,
            "vocab_size": vocab_size,
            "context_lenght": context_lenght,
            "num_layers": num_layers,
            "RoPE_theta": theta,
            "transformerLM_eps": eps,
            "betas": betas,
            "optimizer_eps": optimizer_eps,
            "weight_decay": weight_decay,
            "max_learning_rate": max_learning_rate,
            "min_learning_rate": min_learning_rate,
            "warmUp_iterations": warmup_iterations,
            "batch_size": batch_size,
            "train_iters": train_iters,
            "max_l2_norm": max_l2_norm

        }
    )


    # Initialize closure 
    def closure():
        
        optimizer.zero_grad()

        # get batched data of shape [batch, context_length]
        x, y = data_loading(
            x = train_dataset,
            batch_size= batch_size,
            context_length= context_lenght,
            device= device
        )

        # run forward pass
        logits = transformer_lm(x= x)

        # compute cross entropy loss
        loss = cross_entropy(
            o_batched= logits,
            x_next_b= y
        )

        # compute gradients
        loss.backward()

        # apply gradient clipping
        gradient_clipping(transformer_lm.parameters(), max_l2_norm=max_l2_norm)

        return loss

    # logging time
    t0  = time.perf_counter()

    for epoch in range(train_iters):

        transformer_lm.train()

        # compute time adjusted learning rate
        lr_t = learning_rate_schedule(
            t= epoch,
            alpha_max= max_learning_rate,
            alpha_min= min_learning_rate,
            T_w= warmup_iterations,
            T_c = train_iters
        )

        # update the optimizer
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_t


        # update the optimizer
        loss = optimizer.step(closure)

        # peform validation every 
        if (epoch + 1) % verbose_after == 0:
            with torch.no_grad():

                transformer_lm.eval()

                # get sample from validation
                x_val, y_val = data_loading(
                    x= validation_dataset,
                    batch_size= batch_size,
                    context_length= context_lenght,
                    device=device
                )

                # forward pass
                logits = transformer_lm(x_val)

                # compute loss
                val_loss = cross_entropy(
                    o_batched=logits, 
                    x_next_b=y_val
                )

            # logging
            validation_history.append(val_loss.item())
            run.log(
                {
                    'valid_loss': val_loss.item()
                },
                step= epoch + 1
            )


        # update states
        train_history.append(loss.item())

        # log to wandb
        run.log(
            {
                "train_loss": loss.item(),
                "train_lr": lr_t,
                "perf/elapsed_s": time.perf_counter() - t0
            },
            step= epoch + 1
        )

        # apply checkpointing
        if (epoch + 1) % checkpoint_after == 0:

            # save model, optimizer and current iterations
            save_checkpoint(
                model= transformer_lm,
                optimizer= optimizer,
                iteration= epoch + 1,
                out=f"{save_checkpoints}_step_{epoch+1}.pt"
            )


        # logging train and validation performance
        if verbose_after and (epoch + 1) % verbose_after == 0:

            print(f"Epoch: [{epoch + 1}/{train_iters}]", end="\t")
            print(f"training loss: {loss.item():.3f}", end="\t")
            print(f"validation loss: {val_loss.item():.3f}", end="\n")

    # sync logs
    run.finish()

    return train_history, validation_history
     


def train():

    parser = argparse.ArgumentParser(description="train, optimizer, checkpoint configurations")

    # define argmnets with types and defaults
    parser.add_argument("--d_model", type=int, default=1_280, help="Model dimensions")
    parser.add_argument("--num_heads", type=int, default=12, help="Number of heads")
    parser.add_argument("--d_ff", type=int, default= round((8/3 * 1_280) / 64) * 64, help="Dimension of SwiGLU")
    parser.add_argument("--vocab_size", type=int, default=50_257, help="Vocabulary size")
    parser.add_argument("--context_lenght", type=int, default=1_024, help="Context length")
    parser.add_argument("--num_layers", type=int, default=12, help="Number of layers")
    parser.add_argument("--train_src", type=str, default=None, help="File containing train tokens")
    parser.add_argument("--validation_src", type=str, default=None, help="File containing validation tokens")
    parser.add_argument("--save_checkpoints", type=str, default=None, help="Destination to store checkpoints")
    parser.add_argument("--theta", type=float, default=10_000, help="RoPE Base Frequency")
    parser.add_argument("--device", type=str, default="cpu", help="device to store tensors")
    parser.add_argument("--dtype", type=str, default="float32", help="Floating point precision to be used in training the transformer LM")
    parser.add_argument("--eps", type=float, default=1e-5, help="constant for numerical stability in transformer LM")
    parser.add_argument("--betas", nargs=2, type=float, default=(0.9, 0.999), help="Betas to control first and second moment update in AdamW")
    parser.add_argument("--optimizer_eps", type=float, default=1e-8, help="Numerical stability in AdamW optimizer")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay used in AdamW optimizer")
    parser.add_argument("--train_iters", type=int, default=1, help="Number of training iterations")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--max_learning_rate", type=float, default=1e-2, help="Maximum learning rate")
    parser.add_argument("--min_learning_rate", type=float, default=1e-3, help="Minimum learning rate")
    parser.add_argument("--warmup_iters", type=int, default=2, help="Number of warm-up iteartions")
    parser.add_argument("--checkpoint_after", type=int, default=2, help="Intervals after which to checkpoint")
    parser.add_argument("--verbose_after", type= int, default=2, help="Interval to log train and validation metrics")
    parser.add_argument("--max_l2_norm", type=float, default=1.0, help="Maximum l2 norm for gradient clipping")

    # get argments
    args= parser.parse_args()

    # convert to torch types
    torch_types = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16
    }

    valid_dtype = torch_types[args.dtype]

    # parse args to train routine
    return train_routine(
        d_model= args.d_model,
        num_heads= args.num_heads,
        d_ff= args.d_ff,
        vocab_size= args.vocab_size,
        context_lenght= args.context_lenght,
        num_layers= args.num_layers,
        train_src= args.train_src,
        validation_src= args.validation_src,
        save_checkpoints= args.save_checkpoints,
        theta= args.theta,
        device= args.device,
        dtype= valid_dtype,
        eps= args.eps,
        betas= args.betas,
        optimizer_eps= args.optimizer_eps,
        weight_decay=args.weight_decay,
        train_iters= args.train_iters,
        batch_size= args.batch_size,
        max_learning_rate= args.max_learning_rate,
        min_learning_rate= args.min_learning_rate,
        warmup_iterations= args.warmup_iters,
        checkpoint_after= args.checkpoint_after,
        verbose_after= args.verbose_after
    )


if __name__ == "__main__":
    train()

# Usage [SAMPLE COMMANDLINE INPUT]

# uv run cs336_basics/training.py 
# --train_src "/home/wilfred130/data/tinystories_eot/train.bin"  
# --validation_src "/home/wilfred130/data/tinystories_eot/validation.bin"  
# --save_checkpoints "/home/wilfred130/data/tinystories_eot/checkpoints" 
# --d_model 64 --num_heads 4 --d_ff 128 --num_layers 4 
# --context_length 32 --train_iters 50 --batch_size 4 --checkpoint_after 5 --verbose_after 2

