# 本机环境适配（source 使用；与 jiuge-training/runs/oom-test/driver.sh 同款修复）
# 1) KMD(8月构建) 与 CoreX SDK ABI 错配 -> LD_PRELOAD 强制 iluvatar 4 库
#    （缺这个会 "CUDA error: operation not supported"）
# 2) PYTHONPATH: jiuge src + pyshim(megatron 重定向) + 本交付 runtime
#    （replace 包 / fm9g4b_aka worker 所在）
export _AKA_ROOT=/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1
export REPO=/private/gzh/jiuge-training
export OOM=$REPO/runs/oom-test
export MEG=/private/jiuge-megatron-trace-20261018/Megatron-LM
export PYTHONPATH="$REPO/src:$OOM/pyshim:$_AKA_ROOT/scripts/runtime:${PYTHONPATH:-}"
export LD_PRELOAD="/usr/local/iluvatar/lib64/libcuda.so.1 /usr/local/iluvatar/lib64/libcudart.so.10.2 /usr/local/iluvatar/lib64/libixml.so /usr/local/iluvatar/lib64/libixthunk.so"
export LD_LIBRARY_PATH="/private/gzh/AKA/corex-rt/lib64:/usr/local/iluvatar/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="$_AKA_ROOT/.torch_ext"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONUNBUFFERED=1
