import modal
from cs336_basics.configs import PRESET, runtime_packages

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
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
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

    # Initialize paths
    root_path = Path('/data')

    tinystories_filepath = root_path / "raw/tinystories/TinyStoriesV2-GPT4-train.txt"

    # compute vocab & merges
    vocab, merged_list = train_bpe(
         file_path=tinystories_filepath,
         vocab_size= 10_000,
         special_tokens=['<|endoftext|>'],
         num_processes=8
    )

    # create destination path 
    save_filepath = root_path / "tokenizer/tinystories"


    # make directory if it doesn't exist
    save_filepath.mkdir(parents=True, exist_ok=True)

    with open(save_filepath/ "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    with open(save_filepath/ "merges.pkl", "wb") as f:
        pickle.dump(merged_list, f)


    print("✅Successfully Trained and saved the Dictionary")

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


# @app.local_entrypoint()
# def main(preset: str="a10g", steps: int= 100):
#     fn = train.with_options(**PRESET[preset])
#     print(preset, fn.remote(steps=steps))

@app.local_entrypoint()
def main():
        # dowload_datasets.remote(which=which)
        train_tokenizers_remotely.remote()

