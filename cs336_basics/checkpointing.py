import torch
import os
from typing import BinaryIO, IO


def save_checkpoint(
        model: torch.nn.Module, 
        optimizer: torch.optim.Optimizer, 
        iteration: int, 
        out: os.PathLike | BinaryIO| IO[bytes]
    ):

    # model state dict
    model_state = model.state_dict()
    optimizer_state = optimizer.state_dict()

    # construct obj
    obj = {
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "iteration": iteration 
    }

    # store state
    torch.save(obj, out)


def load_checkpoint(
        src: os.PathLike | BinaryIO | IO[bytes],
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer
):

    # load obj
    obj = torch.load(src)

    # retrieve states
    model_state = obj["model_state"]
    optimizer_state = obj["optimizer_state"]
    iteration = obj["iteration"]

    # load states
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)

    return  iteration