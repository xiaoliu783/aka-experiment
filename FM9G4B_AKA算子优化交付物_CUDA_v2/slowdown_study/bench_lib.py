"""Copy of ix_bench.time_cuda_events / ShiftingPool, so measurements here use the
SAME methodology as the campaign (seed 200, warmup 10, rep 50, 2xL2 flush,
sync -> start.record() -> fn -> end.record() -> sync, median)."""
import ctypes
import random
import statistics

import torch


class ShiftingPool:
    _ALIGN = 256
    _MAX_SHIFT = 2048

    def __init__(self, inputs, outputs, total_iterations, seed=0):
        self._idx = 0
        self._total = total_iterations
        rng = random.Random(seed)
        mult = self._MAX_SHIFT // self._ALIGN
        blocks = [0]
        for _ in range(max(0, total_iterations - 1)):
            blocks.append(blocks[-1] + rng.randint(1, mult))
        self._blocks = blocks
        self._inputs = [self._entry(t) for t in inputs]
        self._outputs = [self._entry(t) for t in outputs]

    def _entry(self, t):
        src = t.detach().contiguous().clone()
        numel = src.numel()
        block = max(1, self._ALIGN // src.element_size())
        pool = torch.empty(numel + self._blocks[-1] * block,
                           dtype=src.dtype, device=src.device)
        return {"pool": pool, "source": src.view(-1), "shape": tuple(src.shape),
                "strides": src.stride(), "numel": numel, "block": block}

    def get_unique_args(self):
        start = self._blocks[self._idx]
        args = []
        for e in self._inputs:
            off = start * e["block"]
            e["pool"].narrow(0, off, e["numel"]).copy_(e["source"])
            args.append(e["pool"].as_strided(e["shape"], e["strides"], off))
        for e in self._outputs:
            off = start * e["block"]
            e["pool"].narrow(0, off, e["numel"]).zero_()
            args.append(e["pool"].as_strided(e["shape"], e["strides"], off))
        return args


def l2_cache_bytes(device=0):
    try:
        rt = ctypes.CDLL("libcudart.so")
        v = ctypes.c_int(0)
        if rt.cudaDeviceGetAttribute(ctypes.byref(v), 38, device) == 0 and v.value > 0:
            return int(v.value)
    except Exception:
        pass
    return 128 * 1024 * 1024


def time_span(fn, inputs, outputs, warmup=10, rep=50, seed=200, device="cuda",
              host_delay_us=0.0):
    """ix_bench.time_cuda_events, optionally with a busy-wait between the start
    event and the call (to measure whether host time lands inside the span)."""
    import time
    cache = torch.empty(2 * l2_cache_bytes(), dtype=torch.int8, device=device)
    pool = ShiftingPool(inputs, outputs, warmup + rep, seed=seed)
    with torch.cuda.device(device):
        torch.cuda.synchronize()
        for _ in range(warmup):
            args = pool.get_unique_args()
            cache.zero_()
            torch.cuda.synchronize()
            fn(*args)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        for i in range(rep):
            args = pool.get_unique_args()
            cache.zero_()
            torch.cuda.synchronize()
            starts[i].record()
            if host_delay_us:
                t_end = time.perf_counter() + host_delay_us * 1e-6
                while time.perf_counter() < t_end:
                    pass
            fn(*args)
            ends[i].record()
            torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    del pool, cache
    return statistics.median(times) * 1000.0, [t * 1000.0 for t in times]  # us


def cpu_time_us(fn, inputs, outputs, reps=200, device="cuda"):
    """Pure host-side wall clock of one fn() submission (no sync inside)."""
    import time
    args = [t for t in inputs] + [t for t in outputs]
    with torch.cuda.device(device):
        for _ in range(20):
            fn(*args)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(*args)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
    return (t1 - t0) / reps * 1e6
