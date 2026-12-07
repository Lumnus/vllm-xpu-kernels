#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build and run the QSA union prefill kernels on a SYCL CPU device (OpenCL
# CPU runtime), DPAS emulated in its operand layouts. Needs a oneAPI icpx in
# PATH. Exit code 0 when every case passes (last line NK-CPU-TEST PASS).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-$(mktemp -d)}
icpx -fsycl -DQSA_UNION_EMULATE_DPAS -O2 -std=c++20 -I "$root/csrc" \
  "$here/qsa_union_prefill_cpu_test.cpp" -o "$out/qsa_union_cpu_test"
ONEAPI_DEVICE_SELECTOR=opencl:cpu "$out/qsa_union_cpu_test"
