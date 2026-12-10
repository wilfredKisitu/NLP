import os
from pathlib import Path
## define fill path


cloud_root = Path("/home/sagemaker-user/data")

configs = {
    'cloud.tinystories.merges': os.path.join(cloud_root, "tinystories_data/tokenizer/merges.pkl"),
    "cloud.tinystories.vocab": os.path.join(cloud_root, "tinystories_data/tokenizer/vocab.pkl"),
    "clould.tinystories.train": os.path.join(cloud_root, "tinystories_data/TinyStories-train.txt"),
    "cloud.tinystories.valid": os.path.join(cloud_root, "tinystories_data/TinyStories-valid.txt"),
    "cloud.tinystories_v2.train": os.path.join(cloud_root, "tinystories_data/TinyStoriesV2-GPT4-train.txt"),
    "cloud.tinystories_v2-valid": os.path.join(cloud_root, "tinystories_data/TinyStoriesV2-GPT4-valid.txt"),
    "cloud.openwebtext_train": os.path.join(cloud_root, "opentextweb_data/openwebtext/openwebtext_train.txt"),
    "cloud.openwebtext_plain": os.path.join(cloud_root, "opentextweb_data/openwebtext/plain_tex"),
    "cloud.checkpoints": os.path.join(cloud_root, "checkpoints"),
    "cloud.tinystories.store_tokens": os.path.join(cloud_root, "tinystories_data/data/tokenizer"),
    "cloud.openwebtext.store_tokens": os.path.join(cloud_root, "opentextweb_data/openwebtext/tokenizer")
}