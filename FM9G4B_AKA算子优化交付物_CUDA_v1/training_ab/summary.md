# FM9G-4B 端到端 A/B 汇总（机器生成）

吞吐口径：每 iteration = 16 样本 = 8192 tokens（GBS16 × seq512）；tokens/s 为 4 卡合计，括号为单卡。

| 配对 | baseline mean/med (ms) | aka mean/med (ms) | 加速比 mean | median | steady |
|---|---|---|---|---|---|
| pair 1 | 12256.9 / 12144.0 | 9259.1 / 9136.5 | **1.324x** | 1.329x | 1.324x |
| pair 2 | 12058.7 / 11947.9 | 9165.1 / 9000.2 | **1.316x** | 1.328x | 1.317x |
| pair 3 | 11996.2 / 11860.7 | 9225.9 / 9132.3 | **1.300x** | 1.299x | 1.301x |
| **平均** | | | **1.313x** | 1.318x | 1.314x |

| 配对 | baseline 吞吐 (样本/s · tokens/s) | aka 吞吐 (样本/s · tokens/s) | 单卡 tokens/s base→aka |
|---|---|---|---|
| pair 1 | 1.305 · 668.4 | 1.728 · 884.7 | 167.1 → 221.2 |
| pair 2 | 1.327 · 679.3 | 1.746 · 893.8 | 169.8 → 223.5 |
| pair 3 | 1.334 · 682.9 | 1.734 · 887.9 | 170.7 → 222.0 |
| **平均(mean 口径)** | **1.322 · 676.9** | **1.736 · 888.8** | 169.2 → 222.2 |
| **平均(median 口径)** | · 683.6 | · 901.3 | |

pair 1 loss 对齐: 最大差 2.70e-03, 均值差 1.29e-03
pair 1 base 逐iter: 13152 12756 12347 12063 12026 12136 12102 12049 12144 12132 12136 12202 12166 12225 12218
pair 1 aka  逐iter: 9954 9718 9692 9163 9085 9125 9130 9157 9152 9103 9116 9157 9128 9136 9072
pair 1 aka 计数器: {"attention_fused": 29760, "bda_add": 59520, "bda_dx_eager": 29760, "bda_elems": 78014054400, "grad_add": 89760, "grad_fill": 15, "grad_fill_elems": 15489907200, "grad_scale_calls": 14, "l2_calls": 15, "l2_plan_built": 1, "l2_tensors": 3735, "mask_verified": 1, "msoftmax_bwd": 14880, "msoftmax_elems": 78014054400, "msoftmax_fwd": 29760, "rmsnorm_bwd_calls": 30000, "rmsnorm_calls": 59760, "rmsnorm_elems": 78328627200, "rope_bwd_calls": 29760, "rope_cast_stripped": 1, "rope_elems": 10726932480, "rope_fused": 59520, "scale_plan_built": 1, "scale_tensors": 5236, "swiglu_bwd_calls": 14880, "swiglu_calls": 29760, "swiglu_elems": 24379392000, "swiglu_fused": 29760}

pair 2 loss 对齐: 最大差 3.07e-03, 均值差 1.49e-03
pair 2 base 逐iter: 12876 12364 12389 11978 11931 12003 11881 11932 11929 11872 11917 11948 12004 11973 11884
pair 2 aka  逐iter: 9918 9963 9625 9002 9000 9122 8908 9065 8992 8934 9062 8974 8934 8994 8985
pair 2 aka 计数器: {"attention_fused": 29760, "bda_add": 59520, "bda_dx_eager": 29760, "bda_elems": 78014054400, "grad_add": 89760, "grad_fill": 15, "grad_fill_elems": 15489907200, "grad_scale_calls": 14, "l2_calls": 15, "l2_plan_built": 1, "l2_tensors": 3735, "mask_verified": 1, "msoftmax_bwd": 14880, "msoftmax_elems": 78014054400, "msoftmax_fwd": 29760, "rmsnorm_bwd_calls": 30000, "rmsnorm_calls": 59760, "rmsnorm_elems": 78328627200, "rope_bwd_calls": 29760, "rope_cast_stripped": 1, "rope_elems": 10726932480, "rope_fused": 59520, "scale_plan_built": 1, "scale_tensors": 5236, "swiglu_bwd_calls": 14880, "swiglu_calls": 29760, "swiglu_elems": 24379392000, "swiglu_fused": 29760}

pair 3 loss 对齐: 最大差 3.07e-03, 均值差 1.45e-03
pair 3 base 逐iter: 12836 12566 12210 11831 11833 11861 11793 11809 11835 11811 11916 11927 11978 11970 11768
pair 3 aka  逐iter: 9908 9795 9024 9111 9623 9134 9132 9164 9128 9155 9146 9106 8986 8981 8998
pair 3 aka 计数器: {"attention_fused": 29760, "bda_add": 59520, "bda_dx_eager": 29760, "bda_elems": 78014054400, "grad_add": 89760, "grad_fill": 15, "grad_fill_elems": 15489907200, "grad_scale_calls": 14, "l2_calls": 15, "l2_plan_built": 1, "l2_tensors": 3735, "mask_verified": 1, "msoftmax_bwd": 14880, "msoftmax_elems": 78014054400, "msoftmax_fwd": 29760, "rmsnorm_bwd_calls": 30000, "rmsnorm_calls": 59760, "rmsnorm_elems": 78328627200, "rope_bwd_calls": 29760, "rope_cast_stripped": 1, "rope_elems": 10726932480, "rope_fused": 59520, "scale_plan_built": 1, "scale_tensors": 5236, "swiglu_bwd_calls": 14880, "swiglu_calls": 29760, "swiglu_elems": 24379392000, "swiglu_fused": 29760}

