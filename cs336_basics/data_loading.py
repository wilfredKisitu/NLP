import numpy as np
import torch

def data_loading(
        x: np.ndarray, 
        batch_size: int, 
        context_length: int, 
        device: torch.device
    ):

    # initialize cache
    n = len(x)

    train_buffer = []
    target_buffer = []

    g_batches = []  # global batches

    for i in range(n - context_length):

        if  len(train_buffer) == batch_size:

            # stack tensors, move to device
            train_toks_t = torch.vstack(train_buffer).to(device)
            target_toks_t = torch.vstack(target_buffer).to(device)

            # append batch
            g_batches.append((train_toks_t, target_toks_t))

            # clear buffers
            train_buffer = []
            target_buffer= []

        # get train and target tokens
        train_toks = x[i : i + context_length]
        target_toks = x[i+1: i+1 + context_length]

        # convert to tensors
        train_toks = torch.tensor(train_toks, dtype=torch.long)
        target_toks = torch.tensor(target_toks, dtype=torch.long)

        train_buffer.append(train_toks)
        target_buffer.append(target_toks)


    # append last valid batch
    if len(train_buffer) != 0 and len(train_buffer) == batch_size:

        # stack tensors, move to device
        train_toks_t = torch.vstack(train_buffer).to(device)
        target_toks_t = torch.vstack(target_buffer).to(device)

        # append to global batches
        g_batches.append((train_toks_t, target_toks_t))

    return g_batches



if __name__ == "__main__":

    np.random.seed(0)
    x = np.random.randint(low=1, high=120, size=(20,))

    context_length = 4

    batched = data_loading(
        x, 
        batch_size=4, 
        context_length=context_length, 
        device="cpu"
    )

    # investigate on the length of the data
    no_batches = len(batched)

    for i, batch in enumerate(batched):
        print(f"Working with batch: {i+1}, of shape {batch[0].shape}")

        train_batch, target_batch = batch

        print("train_batch")
        print(train_batch)
        print("target batch")
        print(target_batch)

        print('-')

    




