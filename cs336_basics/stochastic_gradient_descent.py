from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math


class SGD(torch.optim.Optimizer):

    def __init__(self, params, lr=1e-3, momentum:float=0.9):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = {"lr": lr, "momentum": momentum}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):

        loss = None if closure is None else closure()

        for group in self.param_groups:

            lr = group["lr"] # get the learning rate
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]  # Get state associated with p
                t = state.get("t", 0) # get iteration number from the state, or 0
                grad = p.grad.data  # Get the gradient of loss with respect to p
                p.data -= lr / math.sqrt(t + 1) * grad  # Update weight tensor in-place
                state["t"] = t + 1 # Increment interation number

        return loss




if __name__ == "__main__":

    import torch
    import torch.nn as nn
    from cs336_basics import Linear
    import torch.nn.functional as F


    class Net(nn.Module):

        def __init__(self, in_dims, out_dims):
            super().__init__()

            ln1 = Linear(
                in_features=in_dims, 
                out_features=out_dims
            )
            
            ln2 = Linear(
                in_features=out_dims,
                out_features=out_dims * 2
            )

            self.ln1 = ln1
            self.ln2 = ln2

        def forward(self, x: torch.Tensor) -> torch.Tensor:

            # output layer composition
            return self.ln2(
                F.relu(
                    self.ln1(x)
                )
            )

    in_dims = 512
    out_dims = 1024
    model = Net(in_dims=in_dims, out_dims=out_dims)

    # create input
    x = torch.randn(10, in_dims)
    out = model(x)

    print(f"{x.shape= }")
    print(f"{out.shape= }")


    # investigating internals of SGD
    print(f"\n\nIvestigating Internals of SGD")
            
    sgd = SGD(params= model.parameters(), lr=1e-3, momentum=0.9)

    for p in model.parameters():
        print(p)


    def closure():
        sgd.zero_grad()
        out = model(x)
        loss = out.sum()
        loss.backward()
        return loss

    for step_index in range(2):
        loss = sgd.step(closure)
        print(f"\nAfter step {step_index + 1}: ")
        for p in sgd.param_groups[0]["params"]:
            print("-"*80)
            print(f"{sgd.state[p] = }", f"{p.grad= }", f"{p.data= }", sep="\n")
        print("="*80)
