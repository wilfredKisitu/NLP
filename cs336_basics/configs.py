# Hardware configrations
PRESET = {
    "smoke": {
         "gpu": None, 
         "cpu": 8.0, 
         "memory": 16384, 
         "timeout": 600
        },
    "t4": {
         "gpu": "T4", 
         "cpu": 4.0, 
         "memory": 16384, 
         "timeout": 1800
        },
    "a10g": {
         "gpu": 
         "A10G", 
         "cpu": 4.0, 
         "memory": 116384, 
         "timeout": 3600
        },
    "a100": {
         "gpu": "A100-40GB", 
         "cpu": 8.0, 
         "memory": 32768, 
         "timeout": 3600
        },

    "a10g_x2": {
            "gpu": "A10G:2",
            "cpu": 8.0,
            "memory": 32768,
            "timeout": 3600,
        },
        "l4_x2": {
            "gpu": "L4:2",
            "cpu": 8.0,
            "memory": 32768,
            "timeout": 3600,
        },
        "a100_x2": {
            "gpu": "A100-40GB:2",
            "cpu": 16.0,
            "memory": 65536,
            "timeout": 3600,
        },
        "h100_x2": {
            "gpu": "H100:2",
            "cpu": 16.0,
            "memory": 65536,
            "timeout": 3600,
        },
        "b200": {
        "gpu": "B200",
        "cpu": 8.0,
        "memory": 32768,
        "timeout": 300,
    },
    "b200_x2": {
        "gpu": "B200:2",
        "cpu": 16.0,
        "memory": 65536,
        "timeout": 300,
    },
    "h100": {
        "gpu": "H100",
        "cpu": 8.0,
        "memory": 32768,
        "timeout": 3600,
    },
}

# packages
runtime_packages= [
    "torch==2.11.0",
    "numpy==2.4.4",
    "einops==0.8.2",
    "einx==0.4.2",
    "jaxtyping==0.3.9",
    "regex==2026.3.32",
    "tiktoken==0.12.0",
    "huggingface-hub==2.6.0",
    "pyyaml==6.0.3",
    "tqdm==4.67.3",
    "wandb==0.25.1",
    "psutil==7.2.2",
    "pyarrow",
    "triton",
]

# environment variables
ENV_CONSTANTS = {
    "HF_XET_HIGH_PERFORMANCE": "1"
}