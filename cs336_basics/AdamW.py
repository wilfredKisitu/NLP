import torch
from collections.abc import Callable
from typing import Optional
import math

class AdamW(torch.optim.Optimizer):

    def __init__(
            self, 
            params: list, 
            lr: float= 1e-3,
            betas: tuple[float, float] = (0.9, 0.999), 
            eps: float = 1e-8, 
            weight_decay: float = 1e-2
        ) -> None:
        """
        Args:
            params (list): parameters to be optimized
            betas (tuple): controls update to first and second moment estimate (beta_0, beta_1)
            eps (float): tolerance for numerical stability
            weight_decay (float): weight decay
            lr (float): learning rate
        """


        defaults = {
            'lr': lr,
            'betas': betas,  # (beta_0, beta_1)
            'eps': eps,
            'weight_decay' : weight_decay,
        }

        super().__init__(params, defaults=defaults)

    def step(self, closure: Optional[Callable] = None):

        # compute gradients w.r.t parameters 
        loss = None if closure is None else closure()

        for group in self.param_groups:

            # extract meta information
            lr = group['lr']
            betas = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
    

            # update the params
            for i, p in enumerate(group['params']):

                # skip if grad is None
                if p.grad is None:
                    continue

                # get iteration number t
                state = self.state[p]
                t = state.get("t", 1)
                m = state.get("m", torch.zeros_like(p))
                v = state.get("v", torch.zeros_like(p))  

                # compute adjusted learning rate at iteration t
                lr_t = lr * math.sqrt(1 - betas[1]**t) / (1 - betas[0]**t)

                # apply weight decay
                p.data = p.data - lr * weight_decay * p.data

                # compute m, v of current p
                m = betas[0] * m + (1 - betas[0]) * p.grad.data
                v = betas[1] * v + (1 - betas[1]) * torch.pow(p.grad.data, 2)

                
                # apply moment adjusted weights
                p.data = p.data - lr_t * m / (torch.sqrt(v) + eps)

                # update iteartion number
                state["t"] = t + 1
                state["m"] = m 
                state["v"] = v

        return loss



        
            

