"""Minimal NVRTC + CUDA Driver API (ctypes) launcher, and a load_inline twin.

Purpose: run the *same device source* through the two launch paths the two
deliveries use --

  * ``NvrtcLauncher``  : what every AKA v2 candidate does (NVRTC compile,
    cuModuleLoadDataEx, cuLaunchKernel via ctypes, cuCtxSetCurrent per call)
  * ``inline_launcher``: what v1's kgen.py did (torch.utils.cpp_extension
    .load_inline -> pybind11 -> <<<>>> runtime launch)

-- so the launch path and the device body can be varied independently.
"""
from __future__ import annotations

import ctypes
import os
import threading

import torch

NVCC_ATTEMPTS = (
    ([b"--std=c++14", b"-x", b"ivcore"], "cubin"),
    ([b"--std=c++14", b"-x", b"ivcore"], "ptx"),
    ([b"--std=c++14"], "cubin"),
    ([b"--std=c++14"], "ptx"),
)


def _dlopen(names):
    errs = []
    for n in names:
        try:
            return ctypes.CDLL(n)
        except OSError as e:
            errs.append(f"{n}: {e}")
    raise RuntimeError("cannot load any of " + "; ".join(errs))


def _bind(cuda, nvrtc):
    c = ctypes
    cuda.cuInit.argtypes = [c.c_uint]
    cuda.cuDeviceGet.argtypes = [c.POINTER(c.c_int), c.c_int]
    cuda.cuDevicePrimaryCtxRetain.argtypes = [c.POINTER(c.c_void_p), c.c_int]
    cuda.cuCtxSetCurrent.argtypes = [c.c_void_p]
    cuda.cuModuleLoadDataEx.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_uint,
                                        c.POINTER(c.c_int), c.POINTER(c.c_void_p)]
    cuda.cuModuleGetFunction.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p]
    cuda.cuLaunchKernel.argtypes = [
        c.c_void_p, c.c_uint, c.c_uint, c.c_uint, c.c_uint, c.c_uint, c.c_uint,
        c.c_uint, c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)]
    cuda.cuGetErrorName.argtypes = [c.c_int, c.POINTER(c.c_char_p)]
    nvrtc.nvrtcGetErrorString.restype = c.c_char_p
    nvrtc.nvrtcCreateProgram.argtypes = [c.POINTER(c.c_void_p), c.c_char_p, c.c_char_p,
                                         c.c_int, c.POINTER(c.c_char_p),
                                         c.POINTER(c.c_char_p)]
    nvrtc.nvrtcCompileProgram.argtypes = [c.c_void_p, c.c_int, c.POINTER(c.c_char_p)]
    for fn in ("nvrtcGetPTXSize", "nvrtcGetCUBINSize", "nvrtcGetProgramLogSize"):
        getattr(nvrtc, fn).argtypes = [c.c_void_p, c.POINTER(c.c_size_t)]
    for fn in ("nvrtcGetPTX", "nvrtcGetCUBIN", "nvrtcGetProgramLog"):
        getattr(nvrtc, fn).argtypes = [c.c_void_p, c.c_char_p]


class NvrtcLauncher:
    """Compile ``src`` once, then launch ``kname`` with explicit geometry."""

    _CACHE: dict[str, "NvrtcLauncher"] = {}
    _LOCK = threading.Lock()

    def __init__(self, src: bytes, kname: str, ordinal: int = 0):
        self.cuda = _dlopen(["libcuda.so", "libcuda.so.1"])
        self.nvrtc = _dlopen(["libnvrtc.so", "libnvrtc.so.10.2", "libnvrtc.so.10.2.89"])
        _bind(self.cuda, self.nvrtc)
        self._cu(self.cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._cu(self.cuda.cuDeviceGet(ctypes.byref(dev), ordinal), "cuDeviceGet")
        ctx = ctypes.c_void_p()
        self._cu(self.cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev),
                 "cuDevicePrimaryCtxRetain")
        self.ctx = ctx
        self._cu(self.cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self.func = self._compile(src, kname)

    def _cu(self, rc, where):
        if rc != 0:
            nm = ctypes.c_char_p()
            try:
                self.cuda.cuGetErrorName(rc, ctypes.byref(nm))
            except Exception:
                pass
            detail = nm.value.decode() if nm.value else "?"
            raise RuntimeError(f"CUDA {where}: {rc} ({detail})")

    def _compile(self, src, kname):
        errs = []
        for opts, kind in NVCC_ATTEMPTS:
            try:
                prog = ctypes.c_void_p()
                rc = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"k.cu",
                                                   0, None, None)
                if rc != 0:
                    raise RuntimeError(f"createProgram {rc}")
                arr = (ctypes.c_char_p * len(opts))(*opts)
                rc = self.nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
                if rc != 0:
                    size = ctypes.c_size_t()
                    self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
                    buf = ctypes.create_string_buffer(max(1, size.value))
                    self.nvrtc.nvrtcGetProgramLog(prog, buf)
                    raise RuntimeError(buf.value.decode(errors="replace"))
                size = ctypes.c_size_t()
                if kind == "ptx":
                    self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
                else:
                    self.nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size))
                if size.value == 0:
                    raise RuntimeError("empty image")
                buf = ctypes.create_string_buffer(size.value)
                if kind == "ptx":
                    self.nvrtc.nvrtcGetPTX(prog, buf)
                else:
                    self.nvrtc.nvrtcGetCUBIN(prog, buf)
                mod = ctypes.c_void_p()
                self._cu(self.cuda.cuModuleLoadDataEx(
                    ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p), 0, None, None),
                    "cuModuleLoadDataEx")
                fn = ctypes.c_void_p()
                self._cu(self.cuda.cuModuleGetFunction(
                    ctypes.byref(fn), mod, kname.encode()), "cuModuleGetFunction")
                return fn
            except Exception as e:  # try the next option set
                errs.append(f"[{kind}/{' '.join(o.decode() for o in opts)}] {e}")
        raise RuntimeError("NVRTC failed:\n" + "\n".join(errs[-4:]))

    def launcher(self, block, grid, nargs, with_param_n=False, set_ctx=True):
        """Return fn(*ptrs, n_optional) -> None, i.e. a drop-in for one call."""

        def launch(*args):
            if set_ctx:
                self.cuda.cuCtxSetCurrent(self.ctx)
            cells = [ctypes.c_void_p(a) for a in args[:nargs]]
            cells.append(ctypes.c_longlong(int(args[nargs]))) if with_param_n else None
            params = (ctypes.c_void_p * len(cells))(
                *[ctypes.cast(ctypes.byref(c), ctypes.c_void_p) for c in cells])
            stream = torch.cuda.current_stream().cuda_stream
            rc = self.cuda.cuLaunchKernel(self.func, grid, 1, 1, block, 1, 1, 0,
                                          ctypes.c_void_p(stream), params, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel rc={rc}")

        return launch


INLINE_CPP = r"""
#include <torch/extension.h>
void call(torch::Tensor a, torch::Tensor b, torch::Tensor o, int64_t variant);
"""


def inline_launcher(cuda_source: str, name: str):
    """One load_inline module whose ``call`` switches on ``variant``."""
    from torch.utils import cpp_extension as _ce
    if os.path.isdir("/usr/local/corex"):
        _ce.COREX_HOME = "/usr/local/corex"
        _ce.CUDA_HOME = "/usr/local/corex"
    return _ce.load_inline(
        name=name,
        cpp_sources=INLINE_CPP,
        cuda_sources=cuda_source,
        functions=["call"],
        extra_cuda_cflags=["-x", "ivcore", "-O3"],
        verbose=False,
    ).call
