import numpy as np
import torch
import random



def data_loading(
        x: np.ndarray,
        batch_size: int,
        context_length: int,
        device: str
):

    train_batches = []  # initialize train buffer
    target_batches = []  # initalize target buffer

    n = x.shape[0]  # Length

    for _ in range(batch_size):

        # choose valid start
        start = random.randint(0, n - context_length - 1)  # -1 accounts for target

        # read train
        train_toks = x[start: start + context_length]

        target_toks = x[start + 1: start + 1 + context_length]

        # convert to tensors
        train_toks = torch.tensor(train_toks, dtype=torch.long)
        target_toks = torch.tensor(target_toks, dtype= torch.long)

        # update buffer
        train_batches.append(train_toks)
        target_batches.append(target_toks)


    # convert to long type
    train_batches = torch.vstack(train_batches).to(device)
    target_batches = torch.vstack(target_batches).to(device)

    return train_batches, target_batches



if __name__ == "__main__":

    np.random.seed(0)
    dataset = np.random.randint(low=1, high=120, size=(20,))

    context_length = 7

    x, y = data_loading(
        x= dataset,
        batch_size= 4,
        context_length=context_length,
        device="cpu"
    )

    print(f"{x.shape= }")
    print(f"{y.shape= }")


    




