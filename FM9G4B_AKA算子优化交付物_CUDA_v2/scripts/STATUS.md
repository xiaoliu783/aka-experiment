# TP4PP2 campaign 状态（自动/手动更新）

## 已就绪
- ops_src: 38 个工作区（PP 重算后的 TP4 维度 + 新建 grad_fill__buffer_tp4pp2）
- notes: 38 份（含 v1 同维度地板 + PP2 上下文 + latency 决策口径）
- shim: aka_runs_tp4pp2/bin/sol-execbench（可执行，指向 /usr/local/bin/python3）
- 8 lane × gateway :8100-:8107（lane0/1=opus，lane2-7=sonnet）
- AKA 仓库补丁: plugins/gpu-wiki/schemas/{query.input,query.output}.json 从 tar 恢复

## 判读口径
- 逐区进度: kernel_opt_<op>_cuda_bi_v150_production/memory/v{0..5}.json
- 日志: aka_runs_tp4pp2/logs/campaign_<op>.log, lane<g>.log
- 报告: python3 scripts/make_report_tp4pp2.py  → aka_runs_tp4pp2/reports/report.md
- 对照表: python3 scripts/compare_tp4pp2_vs_v1.py → reports/op_latency_compare.{md,csv}
- 静默复测: python3 scripts/audit_rebench.py ops --gpu 0 --repeats 3
