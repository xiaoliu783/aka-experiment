#!/usr/bin/env python3
"""v2 evaluation queue driver.

Usage:
  v2_eval_queue.py <gpu_id> <version> <ws1> <ws2> ...
Runs the immutable ixbench harness (test_kernel.py --version <version>) for each
workspace sequentially on one GPU, exactly like exp2's run_version.sh, then prints
one summary line per workspace with the RESULT_JSON score.
"""
import json
import os
import re
import subprocess
import sys

GPU = sys.argv[1]
VER = sys.argv[2]
OPS_DIR = "/home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA_v2/ops"
VENV_PY = "/home/zhouao/AKA/.venv-ix/bin/python"

env = dict(os.environ)
env["PATH"] = "/home/zhouao/AKA/.venv-ix/bin:" + env.get("PATH", "")
env["CUDA_VISIBLE_DEVICES"] = GPU
env["SOL_EVAL_TIMEOUT"] = "7200"
env["CUDA_HOME"] = "/usr/local/corex"

for ws in sys.argv[3:]:
    d = os.path.join(OPS_DIR, ws)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    logp = os.path.join(d, "logs", f"{VER}.log")
    with open(logp, "w") as lf:
        rc = subprocess.run([VENV_PY, "test_kernel.py", "--version", VER],
                            cwd=d, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    line = open(logp).read()
    m = re.search(r"RESULT_JSON=(\{.*\})", line)
    score, status = None, "FAIL"
    if m:
        r = json.loads(m.group(1))
        score = r.get("performance_score")
        status = "PASS" if r.get("all_pass") else "FAIL"
    lat = None
    if m:
        r = json.loads(m.group(1))
        lat = r.get("latency_us_arith_mean")
    print(f"[{ws} {VER} gpu{GPU}] exit={rc} {status} score={score} lat_us={lat}", flush=True)
