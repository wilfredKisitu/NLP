# investigation of working with triton kernels
import modal
from cs336_basics.configs import runtime_packages, ENV_CONSTANTS, PRESET
import torch.distributed as dist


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
    import torch.utils.benchmark as benchmark
    from collections.abc import Callable
    from statistics import mean
    from torch.profiler import ProfilerActivity, _ExperimentalConfig, profile
    import time
    from pathlib import Path
    import triton
    import triton.language as tl
    import os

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

    # experimentation with benchmakring
    # create a large tensor
    def cuda_if_available():
        return "cuda" if torch.cuda.is_available() else "cpu"
    
    x = torch.randn(4096, 4096, device= cuda_if_available())

    t = benchmark.Timer(
        stmt="x @ x",
        setup= "torch.cuda.synchronize()",
        globals={"x": x},
        label="matmul",
        sub_label="4096x4096",
        description="fp32"
    )

    m = t.blocked_autorange(min_run_time=1.0)
    print(m) # summary with median and IQR
    print(m.median)  # second per call (float)


    # implementing a custom benchmarking

    def run_operation(dim: int, operation:Callable, single_argment=False) -> Callable:

        # setup: creat two randim dim x dim matrices
        x = torch.randn(dim, dim, device= cuda_if_available())
        y = torch.rand(dim, dim, device= cuda_if_available())

        # return function to perform the operation
        if single_argment:
            return lambda: operation(x)
        
        return lambda: operation(x, y)

    def benchmark(run: Callable, num_warps: int= 1, num_trials: int=3) -> float:

        """Benckmark `func` by running it `num_trails`. Return the average time."""

        # Warm-up first 
        for _ in range(num_warps):
            run()

        torch.cuda.synchronize()  # Wait for CUDA threads to finish

        # Time it for real now!
        times: list[float] = []
        for _ in range(num_trials):
            # Use CUDA events for accurate GPU timing
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()  # Start timing
            run()  # Actually perform computation
            end_event.record()  # End timing

            torch.cuda.synchronize()  # Wait for CUDA threads to finish

            times.append((start_event.elapsed_time(end_event)))

        mean_time = mean(times)
        return mean_time



    matmul = run_operation(dim=1024, operation=lambda a, b: a @ b)

    result = benchmark(matmul)
    print(f"Results from the matmul")
    print(result)

    # set  how timing scale with dimensions
    results = {}
    for dim in [256, 512, 1024, 2048, 4096, 8192]:
        results[dim] = benchmark(run_operation(dim=dim, operation=lambda a, b: a @ b))

    print(f"Results of the ablation study of time against dimesion")
    for dim, t in results.items():
        print(f"Dim: {dim}\ttime: {t:.3f} ms")


    # benchmarking looks at overall time spent
    # profiling; looks at where time is spent

    def profile(run:Callable, num_warmups: int= 1):

        # Warmup
        for _ in range(num_warmups):
            run()

        torch.cuda.synchronize()

        # Run the code with the profiler
        with torch.profiler.profile(
            activities=[ProfilerActivity.CUDA],
            experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True)
        ) as prof:
            run()
            torch.cuda.synchronize()


        # Print out table
        table = prof.key_averages().table(
            sort_by="cuda_time_total",
            max_name_column_width=100,
            row_limit=10
        )

        # Append to profiles.txt
        Path("var/Profiles.txt").mkdir(parents=True, exist_ok=True)
        with open("var/profiles.txt", "a") as f:
            f.write(f"Profile at {time.ctime()}:\n")
            f.write(table)
            f.write("\n\n")
        
        return table

    add_profle = profile(run_operation(dim=2048, operation=lambda a, b: a+ b))
    print(add_profle)

    add_profle = profile(run_operation(dim=128, operation= lambda a, b: a @ b))
    print(add_profle)

    add_profle = profile(run_operation(dim=2048, operation= lambda a, b: a @ b))
    print(add_profle)

    # Naive vs built in GELU activation function

    x = torch.tensor([1.])

    def naive_gelu(x: torch.Tensor):

        return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))

    def builtin_gelu(x: torch.Tensor):
        return torch.nn.functional.gelu(x, approximate="tanh")

    def check_equal_1d(f1, f2):
        x = torch.randn(2048, device=cuda_if_available())
        y1 = f1(x)
        y2 = f2(x)
        assert torch.allclose(y1, y2, atol=1e-6)

    def check_equal_2d(f1, f2):
        x = torch.randn(2, 2048, device=cuda_if_available())
        y1 = f1(x)
        y2 = f2(x)
        assert torch.allclose(y1, y2, atol=1e-6)

    # Impelementation of GELU from scratch in Pytorch
    y1 = naive_gelu(x)
    y2 = builtin_gelu(x)

    check_equal_1d(naive_gelu, builtin_gelu)

    # use compiled version
    compiled_gelu = torch.compile(naive_gelu)
    y2 = compiled_gelu(x)

    check_equal_1d(naive_gelu, compiled_gelu)

    # Benchmakring
    naive_time = benchmark(run_operation(dim=16_384, operation=naive_gelu, single_argment=True))
    buitlin_time = benchmark(run_operation(dim=16_384, operation=builtin_gelu, single_argment=True))
    compiled_time = benchmark(run_operation(dim=16_384, operation=compiled_gelu, single_argment=True))

    print(f"Naive Implementation: {naive_time:.3f} ms")
    print(f"Builtin Implementaion: {buitlin_time:.3f} ms")
    print(f"Compiled Implementation {compiled_time:.3f} ms")

    # profiling gelu
    naive_gelu_profile = profile(run_operation(dim=16_384, operation=naive_gelu, single_argment=True))
    print("Profile for GELU (naive)")
    print(naive_gelu_profile)

    print("Profile for GELU (builtin)")
    built_in_profile = profile(run_operation(dim=16_384, operation=builtin_gelu, single_argment=True))
    print(built_in_profile)

    print("Profile for GELU (compiled)")
    compiled_profile = profile(run_operation(dim=16_384, operation=compiled_gelu, single_argment=True))
    print(compiled_profile)

    x = torch.randn(8_192, device=cuda_if_available())

    def output_ptx(name: str, kernel) -> None:
        ptx = kernel.asm["ptx"]
        with open(f"{name}.ptx", "w") as f:
            f.write(ptx)

    @triton.jit
    def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):

        # Input states at x_ptr
        # Output starts at y_ptr

        pid = tl.program_id(axis=0) # Identifies the block
        start = pid * BLOCK_SIZE    # Starting index of BLOCK

        # Indices where this thread block should operate
        offsets = start + tl.arange(0, BLOCK_SIZE)

        # DOnit read/weirte past the end of the tensor
        mask = offsets < num_elements

        # Read
        x =  tl.load(x_ptr + offsets, mask=mask)

        # approx gelu 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x ^3)))
        # not tl.tanh doesn't exist, use tanh = (exp(2a) - 1) / (exp(2a) + 1)
        a = 0.79788456 * (x + 0.044715 * x * x * x)
        exp = tl.exp(2 * a)
        tanh = (exp - 1) / (exp + 1)
        y = 0.5 * x * (1 + tanh)

        # store
        tl.store(y_ptr + offsets, y, mask=mask)


    def triton_gelu(x: torch.Tensor):
        # Check input
        assert x.is_cuda
        assert x.is_contiguous()

        # allocate output tensor
        y = torch.empty_like(x)

        num_elements = x.numel()
        BLOCK_SIZE = 1024  # Number of threads
        num_blocks = triton.cdiv(num_elements, BLOCK_SIZE)

        # Launch the kernel
        kernel = triton_gelu_kernel[(num_blocks, )](x, y, num_elements, BLOCK_SIZE=BLOCK_SIZE)

        # Write out PTX (look at this layer)
        output_ptx("triton_gelu", kernel)

        return y

    y = triton_gelu(x)

    # check if equal
    check_equal_1d(triton_gelu, naive_gelu) # check for correctness

    torch.cuda.synchronize()

    print(f"Ran and completed as expected")


    ## Implementation and benchmarking the softmax implementation

    # implementation of the naive softmax function
    def naive_softmax(x:torch.Tensor):
        # M: number o frows, N number of columns
        M, N = x.shape

        # compute the max of each row (MN reads, M writes)
        x_max = x.max(dim=1)[0]

        # subtract off the max (MN +M reads, MN writes)
        x = x - x_max[:, None]

        # Compute normalization constant (MN reads, MN writes)
        numerator = torch.exp(x)

        # compute normalization constant (MN reads, M writes)
        denominator = numerator.sum(dim=1)

        # Normalize (MN reads, MN writes)
        y = numerator / denominator[:, None]

        # Total: 5MN + M reads, 3MN  + 2M writes
        return y

    # Implementation of triton softmax
    def triton_softmax(x: torch.Tensor):

        # Allocate output tensor
         y = torch.zeros_like(x)

         # Determine grid
         M, N = x.shape
         block_size = triton.next_power_of_2(N)  # Each block contains all the columns
         num_blocks = M  # Each block is a row

         # Launch kernel 
         triton_softmax_kernel[(num_blocks, )](
             x_ptr= x, y_ptr= y,
             x_row_stride=x.stride(0), y_row_stride=y.stride(0),
             num_cols=N, BLOCK_SIZE=block_size
         )

         return y

    
    @triton.jit
    def triton_softmax_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride, num_cols, BLOCK_SIZE: tl.constexpr):

        assert num_cols <= BLOCK_SIZE

        # Process each row independently
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0,  BLOCK_SIZE)

        # Read from global memory
        x_start_ptr = x_ptr + row_idx * x_row_stride
        x_ptrs = x_start_ptr + col_offsets
        x_row = tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))

        # Compute
        x_row = x_row - tl.max(x_row, axis=0)
        numerator = tl.exp(x_row)
        denominator = tl.sum(numerator, axis=0)
        y_row = numerator / denominator

        # Write back to global memory
        y_start_ptr = y_ptr + row_idx * y_row_stride
        y_ptrs = y_start_ptr + col_offsets
        tl.store(y_ptrs, y_row, mask=col_offsets < num_cols)


    def pytorch_softmax(x: torch.Tensor):
        return torch.nn.functional.softmax(x, dim=-1)

    

    x = torch.tensor([
        [5., 5., 5.],
        [0, 0, 100]
    ], device=cuda_if_available())

    y1 = naive_softmax(x)
    y2 = triton_softmax(x)
    y3 = pytorch_softmax(x)


    # check implementation
    check_equal_2d(pytorch_softmax, naive_softmax)
    check_equal_2d(pytorch_softmax, triton_softmax)

    # working with rows bigger than lock sizes
    x = torch.tensor([ [1, 2, 3, 4], [5, 6, 7, 8]], device= cuda_if_available())

    # define a built in sum
    def built_in_sum(x: torch.Tensor):
        return x.sum(dim=1)


    # built triton row sum
    def triton_row_sum(x: torch.Tensor, BLOCK_SIZE: int= 1024) -> torch.Tensor:
        M, N = x.shape
        y = torch.empty(M, device= cuda_if_available(), dtype=x.dtype)

        row_sum_kernel[(M,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)

        return y


    @triton.jit
    def row_sum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):

        row = tl.program_id(0)  # Wich row are we processing?

        # Accumulator for each thread
        acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        # Loop over the titles
        for start in range(0, N, BLOCK_SIZE):

            cols = start + tl.arange(0, BLOCK_SIZE)
            mask = cols < N
            x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
            acc += x

        result = tl.sum(acc, axis=0)

        tl.store(out_ptr + row, result)

    y2 = triton_row_sum(x)
    y1 = built_in_sum(x)

    check_equal_2d(triton_row_sum, built_in_sum)


    # Implementing matrix multiplicaiton in triton
    a = torch.randn(1024, 1024, device= cuda_if_available())
    b = torch.randn(1024, 1024, device=cuda_if_available())


    # Implement naive matrix multiplication
    def naive_matmul_relu(x: torch.Tensor, y: torch.Tensor):
        # Matmul followed by relu
        return torch.nn.functional.relu(x @ y)


    x = torch.tensor([ [0, 1, 2, 3], [4, 5, 6, 7] ])
    stride_row, stride_col = x.stride()

    # read index
    row = 1
    col = 2

    index = row * stride_row + col * stride_col

    def triton_matmul_relu(a: torch.Tensor, b: torch.Tensor):
        assert a.is_cuda and b.is_cuda
        assert a.is_contiguous() and b.is_contiguous()
        assert a.shape[1] == b.shape[0]

        # A is M x K, B is K x N
        M, K = a.shape
        K, N = b.shape

        # Allcoate output tensor
        c = torch.empty((M, N), device=a.device)

        # Determin grid
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        matmul_relu_kernel[grid](
            a, b, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_M, BLOCK_N, BLOCK_K
        )

        return c

    @triton.jit
    def matmul_relu_kernel(
        a_ptr, b_ptr, c_ptr, # Compute c = a
        M, N, K,  # a is M x K, b is K x N, c os M x N
        stride_am, stride_ak,  # How to naviagte a
        stride_bk, stride_bn,  # How to navigate b
        stride_cm, stride_cn,  # How to navigate c
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr
    ):
        # We are working on the (m , n)-th tile
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        # Indices
        indices_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # Row indices of a [BLOCK_M]
        indices_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # Column indices of b [BLOCK_N]
        indices_k = tl.arange(0, BLOCK_K)  # Row indices of a = column inidces of b [BLOCK_K]

        # Initial matrix of pointers of a and b
        a_ptrs = a_ptr + indices_m[:, None] * stride_am + indices_k[None, :] * stride_ak  # [BLOCK_M, BLOCK_K]
        b_ptrs = b_ptr + indices_k[:, None] * stride_bk + indices_n[None, :] * stride_bn  # [BLOCK_K, BLOCK_N]

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype= tl.float32)

        # Move along row tiles of a, column tiles of b
        for k in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=(indices_m[:, None] < M) & (indices_k[None, :] + k < K), other=0.0)
            b = tl.load(b_ptrs, mask=(indices_k[:, None] + k < K) & (indices_n[None, :] < N), other=0.0)
            acc += tl.dot(a, b, input_precision="ieee")
            a_ptrs += BLOCK_K * stride_ak  # Advance to the next row tile
            b_ptrs += BLOCK_K * stride_bk  # Advance to the next column tile of b

        # Apply activation function (e.g. ReLU)
        acc= tl.maximum(acc, 0.0)

        # Write output tile
        c_ptrs = c_ptr + indices_m[:, None] * stride_cm + indices_n[None, :] * stride_cn
        tl.store(c_ptrs, acc, mask=(indices_m[:, None] < M) & (indices_n[None, :] < N))

    # compute a 
    c_triton = triton_matmul_relu(a, b)
    c_naive = naive_matmul_relu(a, b)

    assert torch.allclose(c_triton, c_naive, atol=1e-3)



### top level functions for running parallel threads
import torch.distributed as dist
import os
import torch.multiprocessing as mp
from collections.abc import Callable
import torch
from inspect import isfunction
import sys


class DisableDistributed:
    """
    Context manager that temporarily disables distributed functions
    """
    def __enter__(self):
        self.old_functions = {}
        for name in dir(dist):
            value = getattr(dist, name, None)
            if isfunction(value):
                self.old_functions[name] = value
                setattr(dist, name, lambda *args, **kwargs: None)

    def __exit__(self, exc_type, exc_value, traceback):
        for name in self.old_functions:
            setattr(dist, name, self.old_functions[name])


def spawn(func: Callable, world_size: int, *args, **kwargs):

    # Launches `world_size` processes that each call `func` on world_size, args, kwargs
    if not sys.gettrace():
        # Normal code path for multiprocessing
        args = (world_size, ) + args + tuple(kwargs.values())
        mp.spawn(func, args=args, nprocs=world_size, join=True)
    else:
        with DisableDistributed():
            args = (0, world_size) + args + tuple(kwargs.values())
            func(**args)


def setup(rank: int, world_size: int):
    """Initialize the distributed environment (called at start of process)"""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"

    if torch.cuda.is_available():
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    else:
        dist.init_process_group('gloo', rank=rank, world_size=world_size)

def cleanup():
    """Cleans up the distributed environment (called at end of process)"""
    torch.distributed.destroy_process_group()


def cuda_if_available(rank):
    return f"cuda:{rank}" if torch.cuda.is_available() else "cpu"

def collective_operation_main(rank: int, world_size: int):

    setup(rank=rank, world_size=world_size)

    try:

        ### All-reduce (dist = torch.distributed)
        dist.barrier()  # Waits for all processes to get to this point 

        

        data = torch.tensor([0., 1, 2, 3], device=cuda_if_available(rank)) + rank

        print(f"Rank {rank} [before all-reduce]: {data}", flush=True)
        dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)  # Modifies tensor in-place
        print(f"Rank {rank} [after-all-reduce]: {data}", flush= True)

        ## Reduce-scatter
        dist.barrier()

        input = torch.arange(world_size, dtype=torch.float32, device= cuda_if_available(rank)) + rank  # Input
        output = torch.empty(1, device=cuda_if_available(rank))  # Allocate output

        print(f"Rank {rank} [before reduce-scatter]: input= {input}, output= {output}", flush= True)
        dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
        print(f"Rank {rank} [after reduce-scatter]: input= {input}, output= {output}", flush=True)

        ### All-gather
        dist.barrier()

        input = output  # Input is the outptu fo reduce-scatter
        output = torch.empty(world_size, device=cuda_if_available(rank))  # Allocate output

        print(f"Rank {rank} [before all gather]: input= {input}, output= {output}", flush=True)
        dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
        print(f"Rank {rank} [after all-gather]: input= {input}, output= {output}", flush= True)
    finally:
        cleanup()



def render_duration(duration: float) -> str:
    if duration < 1e-3:
        return f"{duration * 1e-6:.2f} us"

    if duration < 1:
        return f"{duration * 1e3:.2f} ms"
    return f"{duration:.2f} s"


## benchmarking performance of collective operations
def all_reduce(rank: int, world_size: int, num_elements: int):
    import torch
    import time
    import torch.distributed as dist


    setup(rank, world_size)

    # Create tensor
    data = torch.randn(num_elements, device=cuda_if_available(rank))

    # Warmup
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()  # Wait for all the processes to get here

    # Perform all-reduce
    start_time = time.time()
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()  # Wait for all processes to get here
    end_time = time.time()

    duration = end_time - start_time
    print(f"[all_reduce] Rank {rank}: all_reduce(world_size= {world_size}, num_elements= {num_elements} took {render_duration(duration)})", flush=True)

    # Measure the effective bandwith
    dist.barrier()
    size_bytes = data.element_size() * data.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x b'se send + recieve, world_size - 1 steps in all-reduce
    total_duration = world_size * duration
    bandwith = sent_bytes / total_duration
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth= {round(bandwith / 1024**3)} GB/s", flush=True)

    cleanup()


def reduce_scatter(rank: int, world_size: int, num_elements: int):
    import time
    import torch

    setup(rank, world_size)

    # Create input and outputs
    input = torch.randn(world_size, num_elements, device=cuda_if_available(rank))  # Each rank has a matrix
    output = torch.empty(num_elements, device=cuda_if_available(rank))

    # Warmup
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()

    # Perform reduce-scatter
    start_time = time.time()
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()  # Wait for all the process  to get here
    end_time = time.time()

    duration = end_time - start_time
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter(world_size= {world_size}), num_elements= {num_elements}) took {render_duration(duration)}", flush=True)

    # Measure the effective bandwith
    dist.barrier()
    data_bytes = input.element_size() * input.numel()
    sent_bytes = data_bytes * (world_size - 1)
    total_duration = world_size * duration  # Total time for transmission
    bandwidth = sent_bytes / total_duration

    print(f"[reduce_scatter] Rank {rank}: reduce_scatter measured bandwith= {round(bandwidth / 1024**3)} GB/s", flush=True)

    cleanup()



@app.function(
    image=image,
    memory=1024*4,
    cpu=2.0,
    timeout=300,
    volumes={"/data": vol}
)
def parallelism():
    import torch
    import triton
    import triton.language as tl
    from collections.abc import Callable
    import sys
    import torch.multiprocessing as mp
    import torch.distributed as dist
    from inspect import isfunction
    import os

    print("Investigation of parallelism")

    def cuda_if_available():
        return "cuda" if torch.cuda.is_available() else "cpu"

    # get gpu counts
    no_gpus = torch.cuda.device_count() if cuda_if_available() =="cuda" else 0

    for gpu in range(no_gpus):
        # get gpu information
        gpu_info = torch.cuda.get_device_properties(gpu)
        # print(gpu_info)
        print(f"GPU: {gpu_info.name}", end=" |")
        print(f"Memory: {gpu_info.total_memory / 1e9:.2f} GiB", end=" |")
        print(f"SMs: {gpu_info.multi_processor_count:.2f}", end=" |")
        print(f"L2 cache: {gpu_info.L2_cache_size / 1e6:.2f} MiB")

    
    # Reduce memory access by fusing/tiling
    # Parellism:- reduce communication across GPUs/ nodes 

    # spwan processes
    world_size = max(no_gpus, 1)  # h100_x2 alocates only 2 GPUs
    spawn(collective_operation_main, world_size=world_size)

    # Benchmarking: Investigate the execution time 
    # and bandwidth of collective operations
    spawn(all_reduce, world_size=world_size, num_elements=100*1024**2)
    spawn(reduce_scatter, world_size=world_size, num_elements= 100*1024**2)



#====================================
# DATA PARALLELISM
#====================================
import torch


def generate_sample_data():
    import torch

    batch_size = 128
    num_dim = 1024
    data = torch.randn(batch_size, num_dim)

    return data



def get_init_params(num_inputs: int, num_outputs: int, rank: int) -> torch.nn.Parameter:
    """Create paraemters and put them in the `rank`-th GPU"""
    import torch.nn as nn
    import math

    torch.random.manual_seed(0)  # For reporducibility
    return nn.Parameter(
        torch.randn(num_inputs, num_outputs, device=cuda_if_available(rank=rank)) / math.sqrt(num_outputs)
    ) 

def summarize_tensor(tensor: torch.Tensor):
    return f"Tensor(shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device})"


def data_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_steps: int):

    setup(rank, world_size)

    # Get the slice of data for this rank 
    # (in pratice, each rank should load only its data)
    #  --- B0 ---
    # ---- B1 ---

    batch_size = data.size(0)
    num_dim = data.size(1)

    local_batch_size = batch_size // world_size
    start_idx = rank * local_batch_size
    end_idx = start_idx + local_batch_size

    data = data[start_idx: end_idx].to(cuda_if_available(rank=rank))

    # Create MLP parameters [0], ..., params[num_layers - 1] (each rank has all parameters)
    params = [get_init_params(num_dim, num_dim, rank) for layer in range(num_layers)]
    optimizer = torch.optim.AdamW(params=params, lr=1e-3)  # Each rank has its own optimizer state

    for step in range(num_steps):
        # Forward pass
        x = data
        for param in params:
            x = x @ param
            x = torch.nn.functional.gelu(x)

        loss = x.square().mean()  # Loss function is average squared magnitude

        # Backward pass
        loss.backward()

        # Sync gradients across works (ONLY differene between standard training and DDP)
        for param in params:
            torch.distributed.all_reduce(tensor=param.grad, op=torch.distributed.ReduceOp.AVG, async_op=False)

        # Update parameters
        optimizer.step()

        print(
            f"[data_parallelism] Rank {rank}: step= {step}, loss= {loss.item()}, params= {[summarize_tensor(params[layer]) for layer in range(num_layers)]}", flush=True
        )

    cleanup()


def tensor_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int):
    setup(rank=rank, world_size=world_size)

    data = data.to(cuda_if_available(rank))  # All ranks get the data (batch_size x num_dim)
    batch_size = data.size(0)
    num_dim = data.size(1)

    local_num_dim = num_dim // world_size  # Shard `num_dim`


    # Create model (each rank gets 1 / world_size of the parameters)
    #  |  |  |  |
    # W0 W1 W2 W3
    #  |  |  |  |
    params = [get_init_params(num_dim, local_num_dim, rank) for layer in range(num_layers)]

    # Forward pass
    x = data
    for layer in range(num_layers):

        # Compute activations (batch_size x local_num_dim)
        x = x @ params[layer]  # Note: this is only on a slice of the parameters
        x = torch.nn.functional.gelu(x)


        # Allocate memory for activations (world_size x batch_isze x local_num_dim)
        activations = [torch.empty(batch_size, local_num_dim, device=cuda_if_available(rank)) for _ in range(world_size)]

        # send activations via all gather
        torch.distributed.all_gather(tensor_list=activations, tensor=x, async_op=False)

        activations[rank] = x

        # Concatenate them to get batch_size x num_dim
        x = torch.cat(activations, dim=1)

        
        if layer < num_layers - 1 and x.requires_grad:
            def _all_reduce_gather(grad):
                grad_sum = grad.clone()
                torch.distributed.all_reduce(grad_sum, op=torch.distributed.ReduceOp.SUM)
                return grad_sum

            x.register_hook(_all_reduce_gather)

    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)

    # Backward pass
    loss = x.pow(2).mean()
    loss.backward()

    for layer in range(num_layers):
        print(f"[tensor_parallelism] Rank {rank}: layer {layer} grad {summarize_tensor(params[layer].grad)}", flush=True)


    cleanup()

def int_divide(a: int, b: int):
    assert a % b == 0
    return a // b


def pipelined_parallelism(rank:int, world_size: int, data:torch.Tensor, num_layers: int, num_micro_batches: int):
    setup(rank, world_size)

    # Use all the data
    data = data.to(cuda_if_available(rank))

    batch_size = data.size(0)
    num_dim = data.size(1)

    # Split up layers
    local_num_layers = int_divide(num_layers, world_size)

    # Each rank gets a subset of the layers
    local_params = [get_init_params(num_dim, num_dim, rank) for layer in range(local_num_layers)]

    # Forward pass


    # Breaj up into micro batches to minimize bubble
    micro_batch_size = int_divide(batch_size, num_micro_batches)

    if rank == 0:
        # The data
        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
    else:
        # Allocate memory for activations
        micro_batches = [torch.empty(micro_batch_size, num_dim, device=cuda_if_available(rank)) for _ in range(num_micro_batches)]


    # store input and output tensor (x_in, x_out)
    saved_micro_batches = []

    for x in micro_batches:

        # Get activations from previous rank
        if rank - 1 >= 0:
            torch.distributed.recv(tensor=x, src=rank-1)
            x.requires_grad_(True)  # allow computation of grads on inputs

        # Maintain a copy of inputs / activations from previous rank
        x_in = x

        # Compute layers assigned to this rank
        for param in local_params:
            x = x @ param
            x = torch.nn.functional.gelu(x)


        # save computed gradients [input_tensor, output_tensor]
        saved_micro_batches.append((x_in, x))

        # Send to the next rank
        if rank + 1  < world_size:
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
            torch.distributed.send(tensor=x, dst=rank + 1)

        
    # Backward pass
    for x_in, x_out in saved_micro_batches:

        if rank == world_size - 1:
            # Last stage computes the loss and starts the back propagation
            loss = x_out.pow(2).mean() / num_micro_batches
            loss.backward()
        else:
            # Recive gradient w.r.t x_out from the next rank
            grad_out = torch.empty_like(x_out)
            torch.distributed.recv(tensor=x_out, src=rank + 1)

            # Back propagate through the ranks local gradients
            torch.autograd.backward(tensors=x_out, grad_tensors=grad_out)

        ## send gradientst w.r.t x_in to the previous rank
        if rank - 1 >= 0:
            print(f"[pipeline_parallelism] Rank {rank}: sending grad {summarize_tensor(x_in.grad)} to rank {rank - 1}", flush= True)
            torch.distributed.send(tensor=x_in.grad, dst=rank-1)

    for layer, param in enumerate(local_params):
        print(f"[pipeline_parallelism] Rank {rank}: local layer {layer} grad {summarize_tensor(param.grad)}", flush=True)

    cleanup()



@app.function(
        image=image,
        memory=16*1024,
        volumes={"/data": vol},
        cpu=8.0,
        timeout=300
)
def data_parallelism():
    import torch

    data = generate_sample_data()

    # execute data parallelism
    no_gpus = torch.cuda.device_count()
    world_size = max(no_gpus, 1)
    
    spawn(
        data_parallelism_main, 
        world_size=world_size,
        data=data,
        num_layers= 4,
        num_steps = 1
    )

    # experimenting with tensor parallelism
    spawn(
        tensor_parallelism_main,
        world_size=world_size, 
        data=data,
        num_layers= 4
    )

    # Experiment with spawn
    spawn(
        pipelined_parallelism,
        world_size=world_size,
        data=data,
        num_layers=4,
        num_micro_batches=64
    )

      

@app.local_entrypoint()
def main(preset: str="a10g"):
    fn = data_parallelism.with_options(**PRESET[preset])
    fn.remote() # call remote function