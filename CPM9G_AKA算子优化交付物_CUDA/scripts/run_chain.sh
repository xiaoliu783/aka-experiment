#!/bin/bash
# run_chain.sh <gpu> <version> <op1> <op2> ... — sequential evals on one GPU
GPU=$1; VER=$2; shift 2
for OP in "$@"; do
  bash "$(dirname "$0")/run_version.sh" "$OP" "$VER" "$GPU"
done
