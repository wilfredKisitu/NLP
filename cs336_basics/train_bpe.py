from multiprocessing import Pool
from cs336_basics.pretokenization_example import get_boundaries,read_bytes
import regex as re
from tqdm import tqdm
import os
from collections import Counter
import multiprocessing



## Global abstract types used in the pipeline
type path_type = str
type subword_dict = dict[tuple[bytes], int]
type merged_type = dict[int, list[tuple[bytes, ...]]]

# regex pattern
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""



# get initial subword_freq, merges, best_type
def get_subword_freq(
        file_path: path_type, start: int, 
        end: int, special_tokens: list[str] 
    ) -> tuple[subword_dict, merged_type, tuple[bytes, ...]]:

    # read bytes from disk
    test_string = read_bytes(
        file_path= file_path,
        start= start,
        end= end
    )

    # create pattern
    escaped_tokens = [re.escape(tok) for tok in sorted(
        special_tokens,
        key=len,
        reverse=True
    )]
    special_pattern = re.compile("|".join(escaped_tokens))

    # eliminate special tokens before 
    subwords_freq = Counter()

    for segment in special_pattern.split(test_string):
        # ignore empty segments
        if not segment:
            continue

        for match in re.finditer(PAT, segment):
            # generate bytes
            byte_tuple = tuple([bytes([b]) for b in match.group(0).encode("utf-8")])
            subwords_freq[byte_tuple] += 1

    ## compute merges
    thread_merged = {}
    for k, v in subwords_freq.items():
        byte_pairs = [(k1, k2) for k1, k2 in zip(k[:-1], k[1:])]
        byte_pair_counts = Counter(byte_pairs)

        for byte_k, byte_v in byte_pair_counts.items():

            # increment if existing
            if byte_k in thread_merged.keys():
                thread_merged[byte_k]['value'] += byte_v * v

                if k not in thread_merged[byte_k]['keys']:
                    thread_merged[byte_k]['keys'].add(k)

            else:
                # create new meta infor structure
                thread_merged[byte_k] = {'value': 0, 'keys': set()}
                thread_merged[byte_k]['value'] = byte_v * v

                ## update new key
                thread_merged[byte_k]['keys'].add(k)

    best_pair = max(thread_merged, key= lambda pair: (thread_merged[pair]['value'], pair))

    return subwords_freq, thread_merged, best_pair


def train_bpe(
        file_path: path_type, 
        vocab_size: int, 
        special_tokens: list[str],
        num_processes: int = os.cpu_count()
    ):
    """Trains BPE tokenizer for vocab_size - size of special_tokens times"""

    # Initialization
    merged_list = []
    UTF8_SIZE = 256
    vocab = {b: bytes([b]) for b in range(UTF8_SIZE)}

    # add special tokens to dict
    for i, special_token in enumerate(special_tokens):
        vocab[UTF8_SIZE + i] = special_token.encode("utf-8")


    # Initail subword_freq, merged_freq, and global best
    boundaries = get_boundaries(
        local_path= file_path,
        num_processes= num_processes
    )

    # construct task
    tasks = [(file_path, start, end, special_tokens) for start, end in boundaries]

    # construct each thread input structure
    with multiprocessing.get_context("spawn").Pool(processes= num_processes) as pool:
        results = pool.starmap(get_subword_freq, tasks)

    ## extract [subwords_freq, worker_merged, global_best]

    worker_subwords = Counter()
    worker_merged = {}
    g_worker_best = Counter()

    for subword, merged, best in results:
        worker_subwords.update(subword)

        for thread_k, thread_info in merged.items():
            if thread_k not in worker_merged.keys():
                worker_merged[thread_k] = {'value': 0, 'keys': set()}

                # populate meta information
                worker_merged[thread_k]['value'] = thread_info['value']
                worker_merged[thread_k]['keys'] = set(thread_info['keys'])

            else:
                worker_merged[thread_k]['value'] += thread_info['value']
                worker_merged[thread_k]['keys'].update(thread_info['keys'])

        ## update keys
        g_worker_best[best] += merged[best]['value']

    ## initialize global best
    worker_best = max(
        worker_merged, 
        key= lambda pair: (worker_merged[pair]['value'], pair)
    )

    ## training BPE
    NO_EPOCHS = vocab_size - UTF8_SIZE - len(special_tokens)

    # utility update function

    def update_subword(k, best_pair):
        # Initialize parameters
        n = len(k)
        merged_bytes = b"".join(best_pair)
        new_byte = []
        i = 0

        while i < n:
            if i < n - 1 and k[i] == best_pair[0] and k[i+1] == best_pair[-1]:
                new_byte.append(merged_bytes)
                i += 2
            else:
                new_byte.append(k[i])
                i += 1

        return tuple(new_byte)

    # cache length of dictionary
    vocab_size_t = len(vocab)

    for _ in tqdm(range(NO_EPOCHS)):

        # get pairs corresponding to best pair
        affected_subwords = list(worker_merged[worker_best]['keys'])
        merged_list.append(worker_best)

        ## make updates using affected works only
        for k in affected_subwords:
            # get update key
            new_key = update_subword(k=k, best_pair=worker_best)

            # get old valuues
            word_freq = worker_subwords[k]
            k_pairs = [(k1, k2) for k1, k2 in zip(k[:-1], k[1:])]
            k_freq = Counter(k_pairs)

            # remove old keys from merged
            for k_k , k_v in k_freq.items():
                worker_merged[k_k]['value'] -= k_v * word_freq
                worker_merged[k_k]['keys'].discard(k)

            # replace existing old key
            worker_subwords[new_key] += worker_subwords.pop(k)

            ## count new 
            k2_pairs = [(k1, k2) for k1, k2 in zip(new_key[:-1], new_key[1:])]
            k2_freq = Counter(k2_pairs)

            # increment in new pairs
            for k2_k, k2_v in k2_freq.items():

                # initialize if key does not exist
                if k2_k not in worker_merged.keys():
                    worker_merged[k2_k] = {'value': 0, 'keys': set()}

                worker_merged[k2_k]['value'] += k2_v * word_freq
                worker_merged[k2_k]['keys'].add(new_key)

        ## update worker best
        worker_best = max(worker_merged, key=lambda pair: (worker_merged[pair]['value'], pair))

    # update dictionary
    for i, pair in enumerate(merged_list):
        vocab[vocab_size_t + i] = b"".join(pair)

    return vocab, merged_list

## Usage
def test():
    import pickle
    from pathlib import Path
    import cProfile
    import pstats
    import os
    from .configs import configs


    # Initialize vocabulary size
    tinystories_vocabSize = 10_000  # 10k
    openwebtext_vocabSize = 32_000 # 32k

    # configuration of Profiler
    with cProfile.Profile() as profiler:
        vocab, merged_list = train_bpe(
            file_path=configs["clould.tinystories.train"],
            vocab_size= tinystories_vocabSize,
            special_tokens= ['<|endoftext|>'],
            num_processes=os.cpu_count()
        )

    ## extract profiling information
    stats = pstats.Stats(profiler)
    stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(15)

    # configuration of disk-storage path
    tinystories_savepath = configs["cloud.openwebtext.store_tokens"]
    openwebtext_savepath= configs["cloud.openwebtext.store_tokens"]

    # make directories if does not exist
    save_dir = Path(tinystories_savepath)
    save_dir.mkdir(parents=True, exist_ok=True)

    # save the dictiory
    with open(save_dir/ 'vocab.pkl', "wb") as f:
        pickle.dump(vocab, f)

    with open(save_dir / 'merges.pkl', 'wb') as f:
        pickle.dump(merged_list, f)


    print("✅ Successfully trained tokenizer")
    
if __name__ == "__main__":
    test()


