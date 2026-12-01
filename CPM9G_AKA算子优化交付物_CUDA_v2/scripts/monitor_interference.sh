#!/bin/bash
# 干扰监控：A/B 复测期间每 2s 采样一次——GPU 利用/时钟/显存 + 系统负载 + 其他 GPU 进程。
# 输出 TSV: timestamp, load1, gpu0_util..gpu3_util, gpu0_clock.., other_gpu_procs
OUT=${1:-/tmp/interference_monitor.tsv}
echo -e "ts\tload1\tg0_util\tg1_util\tg2_util\tg3_util\tg0_clk\tg1_clk\tg2_clk\tg3_clk\tgpu_procs" > $OUT
while true; do
  TS=$(date +%H:%M:%S.%3N)
  LOAD=$(cut -d' ' -f1 /proc/loadavg)
  # ixsmi 文本输出解析：每卡一行 "N/A  40C   P0 ... | 64MiB / 32768MiB | 0%"
  UTILS=$(ixsmi 2>/dev/null | grep -oP '\d+(?=%\s+Default)' | tr '\n' ' ')
  CLK=$(ixsmi 2>/dev/null | grep -oP '\d+MHz' | head -8 | awk 'NR%2==1' | tr '\n' ' ')
  PROCS=$(ixsmi 2>/dev/null | grep -A20 "Processes:" | grep -cP '\d+\s+\S+\s+\d+MiB' || true)
  echo -e "$TS\t$LOAD\t$UTILS\t$CLK\t$PROCS" | sed 's/  */\t/g' >> $OUT
  sleep 2
done
