# investigation of working with triton kernels

import triton
import triton.language as tl
import modal
from cs336_basics.configs import runtime_packages, ENV_CONSTANTS, PRESET


app = modal.App("triton-experiments")
vol= modal.Volume.from_name(
    "triton_kernels",
    create_if_missing=True
)


image = (
    modal.Image.debian_slim()
    .pip_install(*runtime_packages)
    .env(ENV_CONSTANTS)
    .add_local_python_source("cs336_basics")
)

# experiment with my kernels
@app.function(
    image=image,
    memory=1024*4,
    cpu=2.0,
    timeout=300,
    volumes={"/data": vol}
)
def get_gpu_information():
    import torch

    # get cuda information
    print("CUDA available: ", torch.cuda.is_available())
    print("GPU count: ", torch.cuda.device_count())
    print("Pytorch CUDA runtime: ", torch.version.cuda)

    # get cuda information
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        vram_gb = props.total_memory / (1024**3)
        vram_mb = props.total_memory / (1024**2)
        l2_mb = props.L2_cache_size / (1024**2)
        print(
            f"[{i}] {props.name} | CC {props.major}.{props.minor} | "
            f"{vram_gb:.2f} GiB ({vram_mb:.0f} MiB) | "
            f"SMs={props.multi_processor_count} | L2={l2_mb:.0f} MiB | "
            f"PCI={props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x} | "
            f"uuid={props.uuid}"
        )

    # number of threads
    num_threads_per_block = 128
    num_registers_per_thread = 160

    # what hardware offers
    max_registers = 65_536
    max_warps = 64    # concurrent warps allowed per SM

    ## what can we run at once 
    assert num_registers_per_thread <= 255
    num_registers_per_block = num_threads_per_block * num_registers_per_thread
    num_blocks = max_registers // num_registers_per_block  # Limited by registers
    num_warps = num_blocks * num_threads_per_block / 32
    occupancy = num_warps / max_warps

    print(f"{num_registers_per_block= }")
    print(f"{num_blocks= }")
    print(f"{num_warps= }")
    print(f"{occupancy= }")




# @app.local_entrypoint()
# def main():
#     get_gpu_information.remote()


@app.local_entrypoint()
def main(preset: str="a10g"):
    fn = get_gpu_information.with_options(**PRESET[preset])
    fn.remote() # call remote function