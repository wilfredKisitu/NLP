from pathlib import Path
import pickle 
import regex as re
from typing import Iterable, Iterator

# define types
type vocab_t = dict[int, bytes]
type merges_t = list[tuple[bytes, bytes]]
type special_tok_t = list[str]



# splitting pattern
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:

    def __init__(self, vocab: vocab_t, merges: merges_t, special_tokens: special_tok_t):

        # cache states
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens

        ## add new tokens
        dict_size = len(vocab)

        if special_tokens:
            for i, tok in enumerate(special_tokens):
                tok_encoded = tok.encode("utf-8")
                if tok_encoded not in self.vocab.values():
                    self.vocab[dict_size + i] = tok_encoded

        self.rev_vocab = {v : k for k, v in vocab.items()}
        self.merge_ranks = {pair: i for i, pair in enumerate(merges)}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens=None):

        # load from file path
        with open(Path(vocab_filepath), "rb") as f:
            vocab = pickle.load(f)

        with open(Path(merges_filepath), "rb") as f:

            merged_list = pickle.load(f)

        return cls(vocab, merged_list, special_tokens)


    @staticmethod
    def scan_one(k_bytes: tuple[bytes], rank_merges: merges_t):

        k_ranks = {}

        for k in zip(k_bytes[:-1], k_bytes[1:]):
            if k in rank_merges:
                k_ranks[k]  =  rank_merges[k]

        ## catch empty cases
        if not k_ranks:
            return list(k_bytes)

        least_rank = min(k_ranks, key= lambda k: (k_ranks[k], k))

        i = 0
        n = len(k_bytes)

        new_key = []

        while i < n:
            if i < n - 1 and k_bytes[i] == least_rank[0] and k_bytes[i+1] == least_rank[-1]:
                new_key.append(b"".join(least_rank))
                i += 2

            else:
                new_key.append(k_bytes[i])
                i += 1

        return new_key



    ## encode method
    def encode(self, text: str) -> list[int]:

        tok_ids = []

        def get_tokId(segment):

            tok_ids = []

            for match in re.finditer(PAT,  segment):

                # cache states
                k_bytes = tuple(bytes([b]) for b in match.group(0).encode("utf-8"))
                new_byte = Tokenizer.scan_one(k_bytes, self.merge_ranks)


                while True:

                    if tuple(new_byte) == k_bytes:
                        break

                    # evolve search
                    k_bytes = tuple(new_byte)
                    new_byte = Tokenizer.scan_one(k_bytes, self.merge_ranks)

                # update state

                tok_id = [self.rev_vocab[b] for b in new_byte]
                tok_ids.extend(tok_id)

            return tok_ids

        if self.special_tokens:

            escape_toks = [re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)]
            special_pattern = re.compile("(" + "|".join(escape_toks) + ")")

            for segment in re.split(special_pattern, text):

                if not segment:
                    continue

                if segment in self.special_tokens:

                    tok_encode = segment.encode("utf-8")
                    tok_ids.append(self.rev_vocab[tok_encode])

                else:

                    tok_ids.extend(get_tokId(segment))

        else:

            tok_ids.extend(get_tokId(text))

        return tok_ids



    def encode_iterable(self, iterable: Iterable) -> Iterator[int]:


        def get_tokId(segment):

            for match in re.finditer(PAT, segment):

                # cache states
                k_bytes = tuple(bytes([b]) for b in match.group(0).encode("utf-8"))
                new_byte = Tokenizer.scan_one(k_bytes, self.merge_ranks)

                while True:

                    if tuple(new_byte) == k_bytes:
                        break

                    # evolve search
                    k_bytes = tuple(new_byte)
                    new_byte = Tokenizer.scan_one(k_bytes, self.merge_ranks)


                tok_id = [self.rev_vocab[b] for b in new_byte]
                yield from tok_id


        if self.special_tokens:

            # create search pattern
            escape_toks = [re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)]
            specail_pattern = re.compile("(" + "|".join(escape_toks) + ")")


        for text in iterable:

            if self.special_tokens:

                for segment in re.split(specail_pattern, text):

                    if not segment:
                        continue

                    elif segment in self.special_tokens:
                        tok_encoded = segment.encode("utf-8")
                        yield self.rev_vocab[tok_encoded]

                    else:

                        yield from get_tokId(segment)

            else:
                yield from get_tokId(text) 



    def decode(self, ids: list[int]) -> str:

        mapped_bytes = []

        for id in ids:
            tok = self.vocab[id]
            mapped_bytes.append(tok)

        ## merge bytes
        mapped_bytes = b"".join(mapped_bytes)
        return mapped_bytes.decode("utf-8", errors="replace") 



## Usage
def test():
    from cs336_basics.pretokenization_example import get_boundaries, read_bytes
    from tqdm import tqdm
    import pickle as pickle
    import os
    from pathlib import Path
    import numpy as np

    root = Path('/home/wilfred130/data')

    file_path = os.path.join(root, 'tinystories_eot')
    merges_path = os.path.join(root, 'tokenizer/merges.pkl')
    vocab_path = os.path.join(root, 'tokenizer/vocab.pkl')

    train_path = os.path.join(root, 'tinystories_eot/train')
    validation_path = os.path.join(root, 'tinystories_eot/validation')

    boundaries = get_boundaries(
        local_path = train_path,
        num_processes=1
    )

    print(boundaries)

    ## text 
    text = read_bytes(validation_path, *boundaries[0])

    ## using tokenizer path
    tokenizer = Tokenizer.from_files(
        vocab_path, 
        merges_path, 
        special_tokens=['<|endoftext|>']
    )

    # buffer for tokens
    token_ids = []

    for token_id in tqdm(tokenizer.encode_iterable([text])):

        # get training id
        token_ids.append(token_id)

    token_ids = np.array(token_ids, dtype= np.uint16)

    # convert into numpy
    token_ids = np.array(token_ids, dtype=np.uint16)

    with open(Path(file_path) / 'validation.bin', "wb") as f:
        np.save(f, token_ids)

if __name__ == "__main__":
    test()
            

        