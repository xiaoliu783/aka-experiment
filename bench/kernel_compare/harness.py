"""共享逻辑：算子注册表、输入生成、形式(form)加载、正确性校验。

两个测评脚本（bench_official_cupti.py / bench_do_bench.py）只负责计时方法本身，
算子/输入/变体构造全部在这里，保证两个口径测的是同一批东西。

目录约定（本文件夹自包含实现代码，不复制数据）：
  ops/<op>/reference.py     eager 参考实现（与题库逐字节一致；含 custom generate_inputs）
  ops/<op>/kernel_cuda.py   AKA 优化 CUDA kernel（NVRTC 运行时编译，DPS: run(*inputs, out)）
  ops/<op>/kernel_gluon.py  （仅 swiglu）v13 Triton/Gluon 交付 kernel（DPS）
shape/dtype/输入分布的 ground truth 直接读题库：
  /home/zhouao/AKA/bench/<op>/definition.json + workload.jsonl（首行）

形式（form）定义 —— 每个算子三种，swiglu 额外保留两个历史对照：
  eager    reference.run（返回值风格，官方 speedup 分母）
  compile  torch.compile(reference 逻辑, mode="max-autotune-no-cudagraphs", dynamic=False)
           （moe 用等价 gather+bmm 重写：reference 的掩码循环是数据依赖控制流，
             torch.compile 会 graph break；重写后数学语义一致，见各算子 correctness）
  cuda     ops/<op>/kernel_cuda.py::run（DPS，写预分配 out）
  compile_cudagraphs  （仅 swiglu）mode="max-autotune" 含 cudagraphs——与官方口径的
                      指针移位机制相克（每次调用被迫 D2D 拷贝输入），历史对照
  gluon_v13           （仅 swiglu）Triton campaign 交付 kernel，官方口径 8.3-8.6x

调用约定统一为 fn(*inputs, *outputs)：返回值风格 outputs=[]；DPS outputs=[out]。
与 SOL eval_driver 调用 time_runnable 的方式一致，DPS 的 out 由计时器传入
（官方口径下是 ShiftingMemoryPoolAllocator 的移位副本）。
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

BANK = Path("/home/zhouao/AKA/bench")          # 题库 ground truth
HERE = Path(__file__).resolve().parent
OPS_DIR = HERE / "ops"
RESULT = HERE / "result.json"

OP_ORDER = [
    "swiglu",
    "dense_fused_attention",
    "moe_grouped_gemm",
    "residual_add_rmsnorm",
    "vocab_parallel_cross_entropy",
]

SEED = 200                     # SOL 固定 seed
ATOL = RTOL = 0.01             # SOL tolerance
REQUIRED_MATCHED = 0.99
COMPILE_MODE = "max-autotune-no-cudagraphs"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class OpSpec:
    name: str
    axes: dict
    definition: dict
    ref_mod: Any
    inputs: list               # 顺序与 definition["inputs"] 一致的 CUDA 张量
    out: torch.Tensor          # 单输出（本套算子全部只有一个 out），DPS 形式用


@dataclass
class Form:
    label: str
    fn: Callable               # fn(*inputs, *outputs)
    outputs: list              # [] = 返回值风格；[out] = DPS
    note: str = ""


def _resolve(shape, axes):
    return [axes[a] if isinstance(a, str) else a for a in shape]


def load_op(name: str) -> OpSpec:
    definition = json.loads((BANK / name / "definition.json").read_text())
    lines = [l for l in (BANK / name / "workload.jsonl").read_text().splitlines() if l.strip()]
    for l in lines:            # 单行 JSONL 完整性检查（曾被编辑器格式化坑过）
        json.loads(l)
    workload = json.loads(lines[0])
    ref_mod = load_module(OPS_DIR / name / "reference.py", f"{name}_reference")

    torch.manual_seed(SEED)
    axes = workload["axes"]
    entry = definition.get("custom_inputs_entrypoint")
    if entry:
        inputs = list(getattr(ref_mod, entry)(axes, "cuda").values())
    else:
        inputs = [
            torch.randn(_resolve(m["shape"], axes), device="cuda", dtype=getattr(torch, m["dtype"]))
            for m in definition["inputs"].values()
        ]
    out_meta = next(iter(definition["outputs"].values()))
    out = torch.empty(
        _resolve(out_meta["shape"], axes), device="cuda", dtype=getattr(torch, out_meta["dtype"])
    )
    return OpSpec(name=name, axes=axes, definition=definition, ref_mod=ref_mod,
                  inputs=inputs, out=out)


def _moe_compile_impl(x, weights, expert_ids):
    # reference 掩码循环的 compile 友好等价式：gather 每 token 的专家权重后批量 matmul
    w = weights[expert_ids].transpose(1, 2)             # [M, N, K] -> [M, K, N]
    return torch.bmm(x.unsqueeze(1), w).squeeze(1)      # [M, N]


def build_forms(spec: OpSpec) -> dict[str, Form]:
    ref = spec.ref_mod
    forms: dict[str, Form] = {}

    forms["eager"] = Form("eager", ref.run, [], "PyTorch eager reference（分母）")

    impl = _moe_compile_impl if spec.name == "moe_grouped_gemm" else ref.run
    compiled = torch.compile(impl, mode=COMPILE_MODE, dynamic=False)
    forms["compile"] = Form("compile", compiled, [],
                            f"torch.compile(mode={COMPILE_MODE!r}, dynamic=False)")

    cuda_mod = load_module(OPS_DIR / spec.name / "kernel_cuda.py", f"{spec.name}_cuda")
    forms["cuda"] = Form("cuda", cuda_mod.run, [spec.out],
                         "AKA 自写 CUDA kernel（NVRTC + driver API，DPS）")

    if spec.name == "swiglu":
        compiled_cg = torch.compile(impl, mode="max-autotune", dynamic=False)
        forms["compile_cudagraphs"] = Form("compile_cudagraphs", compiled_cg, [],
                                           "torch.compile(mode='max-autotune')，含 cudagraphs（历史对照）")
        gluon_mod = load_module(OPS_DIR / "swiglu" / "kernel_gluon.py", "swiglu_gluon")
        forms["gluon_v13"] = Form("gluon_v13", gluon_mod.run, [spec.out],
                                  "v13 Triton/Gluon campaign 交付 kernel（DPS）")
    return forms


def call_form(form: Form, inputs: list) -> torch.Tensor:
    """执行一次并返回输出张量（DPS 返回 out 缓冲区本身，调用方负责及时 clone）。"""
    ret = form.fn(*inputs, *form.outputs)
    return form.outputs[0] if form.outputs else ret


def matched_ratio(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.float(), ref.float()
    return ((got - ref).abs() <= ATOL + RTOL * ref.abs()).float().mean().item()


def check_correctness(forms: dict[str, Form], inputs: list) -> dict[str, dict]:
    base = call_form(forms["eager"], inputs).float()
    report = {}
    for label, form in forms.items():
        got = call_form(form, inputs).detach().clone()   # 立即 clone：cudagraph/共享 out 会被复用
        mr = matched_ratio(got, base)
        report[label] = {
            "matched_ratio": round(mr, 6),
            "max_abs_err": float((got.float() - base).abs().max().item()),
            "passed": mr >= REQUIRED_MATCHED,
        }
    return report


def load_result() -> dict:
    return json.loads(RESULT.read_text()) if RESULT.exists() else {}


def save_result(data: dict) -> None:
    RESULT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def environment() -> dict:
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
