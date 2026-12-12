import modal
from cs336_basics.configs import PRESET, runtime_packages, ENV_CONSTANTS
from pathlib import Path

# Initialize Volume
app = modal.App("cs336-train")
vol = modal.Volume.from_name(
     "cs336-data", 
     create_if_missing=True
)

# Initialize Image
image = (
    modal.Image.debian_slim()
    .pip_install(*runtime_packages)
    .env(ENV_CONSTANTS)
    .add_local_python_source("cs336_basics")
)


# Utils to download and store datasets
@app.function(
    image= image, 
    cpu=8.0,
    memory=8192, 
    volumes={"/data": vol}, 
    timeout=3600
)
def dowload_datasets(which: str="tinystories"):
    
    from huggingface_hub import snapshot_download, HfApi
    from pathlib import Path

    # Initialize configurations
    api = HfApi()
    raw_dir = Path("/data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    if which in ("tinystories", "all"):

        # Get file patterns
        files = api.list_repo_files(
             "roneneldan/TinyStories", 
             repo_type="dataset"
        )

        # get GPT-V2 patterns
        patterns = [f for f in files if f.endswith(".txt") and "V2-GPT4" in f]
        if not patterns:
             patterns = [f for f in files if f.endswith((".txt", "parquet"))]


        snapshot_download(
            repo_id="roneneldan/TinyStories",
            repo_type="dataset",
            local_dir= str(raw_dir/"tinystories"),
            allow_patterns=patterns
        )

    if which in ("openwebtext", "all"):

        # Get file patterns
        files = api.list_repo_files(
             "Skylion007/openwebtext", 
             repo_type="dataset"
        )
        patterns = [f for f in files if f.startswith("plain_text/") and f.endswith(".parquet")]
        snapshot_download(
            repo_id="Skylion007/openwebtext",
            repo_type="dataset",
            local_dir=str(raw_dir/"openwebtext"),
            allow_patterns=patterns
        )

    vol.commit()


# Sample training function
@app.function(
    image=image,
    # gpu="T4",
    cpu=4.0,
    memory=16384,
    volumes={"/data": vol},
    timeout=3600
)
def train(steps: int= 100):

    import os
    import shutil
    import torch
    import time

    # performance counter
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    disk = shutil.disk_usage("/data")

    # print parameters
    print({
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device =="cuda" else None,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if device== "cuda" else 0,
        "cpu_count": os.cpu_count(),
        "data_free_gb": round(disk.free / 1e9, 2)
    })

    # replace with a simple 
    x = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16 if device== "cuda" else torch.float32)

    for _ in range(steps):
        x = x @ x
        x = x / (x.norm() + 1e-6)

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    vol.commit()

    return {
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram_gb, 2)
    }




# Utility to convert shard .parquet into a single train.txt
def parquet_dir_to_txt(
    parquet_path: str | Path,
    out_txt: str | Path,
    column: str = "text",
    delimiter: str = "<|endoftext|>",
    batch_size: int = 2048,
    max_docs: int | None = None,
) -> int:
    """Stream text records from .parquet file(s) into a single UTF-8 .txt file."""
    import pyarrow.parquet as pq

    src = Path(parquet_path)
    shards = sorted(src.rglob("*.parquet")) if src.is_dir() else [src]
    if not shards:
        raise FileNotFoundError(f"No .parquet files found at {src}")

    out = Path(out_txt)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_suffix(out.suffix + ".tmp")

    written = 0
    with open(tmp_out, "w", encoding="utf-8", buffering=8 * 1024 * 1024) as f:
        for shard in shards:
            pf = pq.ParquetFile(shard)
            if column not in pf.schema_arrow.names:
                raise KeyError(
                    f"Column {column!r} not in {shard.name}: {pf.schema_arrow.names}"
                )

            for batch in pf.iter_batches(batch_size=batch_size, columns=[column]):
                for doc in batch.column(0).to_pylist():
                    if not doc:
                        continue
                    f.write(doc)
                    f.write(delimiter)
                    written += 1
                    if max_docs is not None and written >= max_docs:
                        f.flush()
                        tmp_out.replace(out)
                        return written

    tmp_out.replace(out)
    return written

# remote function to convert shard.parquet into text
@app.function(
    image=image,
    memory=32_768,
    cpu=8.0,
    volumes={"/data": vol},
    timeout=60*60
)
def convert_openweb_to_text():
    from pathlib import Path

    vol.reload()

    written = parquet_dir_to_txt(
        parquet_path=Path("/data/raw/openwebtext/plain_text"),
        out_txt= Path('/data/raw/openwebtext/train.txt'),
    )

    vol.commit()
    print("✅Done converting shard parquet into single txt file")
    return {"docs_written": written}


# Building tokenizers
@app.function(
    image= image,
    cpu=8,
    memory=32_768,
    volumes={"/data": vol},
    timeout=3600
)
def train_tokenizers_remotely():
    from cs336_basics import train_bpe
    from pathlib import Path
    import pickle


    root_path = Path("/data")
    token_configs = {
        "tinystories": {
            "file_path": root_path / "raw/tinystories/TinyStoriesV2-GPT4-train.txt",
            "vocab_size": 10_000,
            "special_tokens": ['<|endoftext|>'],
            "num_processes": 8,
            "save_filepath": root_path / "tokenizer/tinystories"
        },

        # # Uncomment to include openwebtext [this requires <= 12 hours on 100GB ram]
        # "openwebtext": {
        #     "file_path": root_path / "openwebtext/train.txt",
        #     "vocab_size": 32_000,
        #     "special_tokens": ['<|endoftext|>'],
        #     "num_processes": 16,
        #     "save_filepath": root_path / "tokenizer/openwebtext"
        # }
    }

    # loop over the dataset
    
    for dataset in token_configs.keys():

        # compute merges and vocab
        vocab, merged_list = train_bpe(
            file_path= token_configs[dataset]["file_path"],
            vocab_size= token_configs[dataset]["vocab_size"],
            special_tokens= token_configs[dataset]["special_tokens"],
            num_processes= token_configs[dataset]["num_processes"],
        )

        # make save path 
        token_configs[dataset]["save_filepath"].mkdir(parents=True, exist_ok=True)

        # save vocabulary
        with open(token_configs[dataset]["save_filepath"] / "vocab.pkl", "wb") as f:

            pickle.dump(vocab, f)

        # save merges
        with open(token_configs[dataset]["save_filepath"] / "merges.pkl", "wb") as f:
            pickle.dump(merged_list, f)


        print(f"✅ Successfully trained BPE for {dataset}")

    # commit
    vol.commit()


## Train and store tokenizers
@app.function(
    image=image,
    cpu=8.0,
    memory=32_768,
    volumes={"/data": vol},
    timeout=3600*12
)
def tokenizer_dataset():
    from pathlib import Path
    from cs336_basics import read_bytes, get_boundaries, Tokenizer
    from tqdm import tqdm
    import numpy as np

    root_path =  Path("/data")

    vocab_configs = {
        "tinystories": {
            "train_path": root_path / "raw/tinystories/TinyStoriesV2-GPT4-train.txt",
            "valid_path": root_path / "raw/tinystories/TinyStoriesV2-GPT4-valid.txt",
            "merges_path": root_path / "tokenizer/tinystories/merges.pkl",
            "vocab_path": root_path / root_path / "tokenizer/tinystories/vocab.pkl",
            "save_path": root_path / root_path / "token_ids/tinystories"
        },

        # # Un-comment to get tokenIds for openwebtext
        # "openwebtext": {
        #     "train_path": root_path / "openwebtext/train.txt",
        #     "valid_path": "",
        #     "merges_path": root_path / "tokenizer/openwebtext/merges.pkl",
        #     "vocab_path": root_path / "tokenizer/openwebtext/vocab.pkl",
        #     "save_path": root_path / "token_ids/openwebtext"
        # }
    }


    for dataset in vocab_configs.keys():

        # Initiate dynamic references
        sub_keys = ["train_path", "valid_path"]
        sub_extensions = ["train.bin", "validation.bin"]

        for sub_key, extension in zip(sub_keys, sub_extensions):

            # read boundaries
            boundaries = get_boundaries(
                local_path= vocab_configs[dataset][sub_key],
                num_processes= 1
            )

            # read text
            text = read_bytes(
                vocab_configs[dataset][sub_key],
                *boundaries[0]
            )

            # create tokenizer
            tokenizer = Tokenizer.from_files(
                vocab_filepath= vocab_configs[dataset]["vocab_path"],
                merges_filepath= vocab_configs[dataset]["merges_path"],
                special_tokens= ['<|endoftext|>']
            )

            # buffer tokens
            token_ids = []

            for token_id in tqdm(tokenizer.encode_iterable([text])):

                # append read token id
                token_ids.append(token_id)

            # convert to numy arrays
            token_ids = np.array(token_ids, dtype=np.uint16)

            # make directory if it does not exist
            (vocab_configs[dataset]["save_path"] / extension).mkdir(parents=True, exist_ok=True)

            # save 
            with open(vocab_configs[dataset]["save_path"] / extension, "wb") as f:
                np.save(f, token_ids)

    # commit changes to volume
    vol.commit()




@app.local_entrypoint()
def main():
        # dowload_datasets.remote(which=which)
        # convert_openweb_to_text.remote()
        # train_tokenizers_remotely.remote()
        tokenizer_dataset.remote()




# @app.local_entrypoint()
# def main(preset: str="a10g", steps: int= 100):
#     fn = train.with_options(**PRESET[preset])
#     print(preset, fn.remote(steps=steps))
