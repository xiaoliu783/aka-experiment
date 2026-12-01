# 累加融合 kernel（gradient_accumulation_fusion）源码导出

dW GEMM 直接累加进 fp32 main_grad 的完整链路，按"可读源码层 → 二进制层"组织：

| 文件 | 层 | 内容 |
|---|---|---|
| `02_te_linear_backward_callsite.py.txt` | Python（可读） | TE Linear 反向调用点：`gemm_with_blocklimit(grad_output.t(), input, weight.main_grad, fusion_grad=True)`（linear.py:203），`grad_added_to_main_grad` 标记逻辑 |
| `01_python_binding_gemm.py.txt` | Python（可读） | 绑定：`ixte_torch._gemm_with_blocklimit(A, B, C, limit_block, fusion_grad)`（cpp_extensions/gemm.py:24-28） |
| `03_ixte_host_gemm_with_blocklimit.txt` | C++ host（闭源，符号证据） | ixte_torch.so / libixte_common.so 符号表；host 层把 fusion_grad=True 转成 ixblas GEMM 的 beta=1 调用，C 指针直接传 fp32 main_grad |
| `gemm_tcu_h_256x256x32_TT_fp32accum_wgrad.sass` | device（闭源，SASS） | 实际发射的累加 GEMM 内核 SASS（2052 行，ivcore11） |

## device kernel 的确定方法

最小复现（`/tmp/probe_fusion_grad.py`）：以 CPM9G 真实 wgrad 形状调
`gemm_with_blocklimit(A_bf16, B_bf16, C_fp32_main_grad, fusion_grad=True)`，
torch.profiler 抓到实际 kernel：

```
gemm_tcu_h<256,256,32,64,64,2, TT, Category0, EdgeCheck0, Boundary2,
           false, float, false, 4,4, float, float, bf16, bf16>
```

与 exp1 导出的普通 wgrad 变体（bf16 输出）相比，**输出/累加类型为 float**
——即 fp32 main_grad 累加版，epilogue 内 C = α·A·B + 1.0·C（fp32），
这就是"dW GEMM + main_grad 累加"融合的全部内容：同一条 GEMM 内核，
beta=1 + fp32 C，省掉 DDP 里单独的 `main_grad.add_()`。

SASS 提取命令（复现用）：
```
ixobjdump --sass --fun _ZN18Gemm_tcu_mr_kernel10gemm_tcu_hILj256ELj256ELj32ELj64ELj64ELj2ELb1ELb1EL23ixblasTCUGEMMCategory_t0ELN5ixmma15MMEdgeCheckModeE0EL20ixblasGEMMBoundary_t2ELb0EfLb0ELj4ELj4Eff13__nv_bfloat16S5_EEvPT16_PKT17_PKT18_iiiiiiT15_SE_lll21ixblasGEMMBatchMode_ti \
  /usr/local/corex-4.3.0/lib64/libcublasLt.so.10.2.3.254
```
