from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):

    def __init__(self, params, lr=1e-3):

        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = {'lr': lr}
        super().__init__(params, defaults=defaults)

    def step(self, closure: Optional[Callable] = None):

        # closure is a callable function
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group['lr']

            for p in group['params']:

                if p.grad is None:
                    continue

                state = self.state[p]  # get state associate with p
                t = state.get("t", 0)  # Get iteration number from the state, or O
                grad = p.grad.data

                p.data -= lr / math.sqrt(t + 1) * grad

                state["t"] = t + 1 # Increment iteration number

        return loss


if __name__ == "__main__":

    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))

    def closure():
        opt.zero_grad()
        loss = (weights**2).mean()
        loss.backward()

        return loss.item()

    lrs = [1e1, 1e2, 1e3]

    for lr in lrs:
        opt = SGD([weights], lr=lr)

        print(f"\n\nLearning rate: {lr}\n")
        for t in range(10):
            loss = opt.step(closure)
            print(f"Loss = {loss:5e}")

        print("="*20)
