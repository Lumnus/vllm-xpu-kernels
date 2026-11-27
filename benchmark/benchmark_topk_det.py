# SPDX-License-Identifier: Apache-2.0
"""Cost of top_k_per_row's deterministic order, one process per arm:

    VLLM_XPU_TOPK_DETERMINISTIC=0 python benchmark/benchmark_topk_det.py
    VLLM_XPU_TOPK_DETERMINISTIC=1 python benchmark/benchmark_topk_det.py

Rows are sparse-indexer shaped: block scores off an INT8 dot (few distinct
values), topK 512, decode launches of 1-64 rows and prefill launches of up to
1024 rows. Prints one CSV line per shape: median and p90 microseconds.
"""

import os

import numpy as np
import torch

from tests.register_ops import topk_per_row_decode, topk_per_row_prefill

ITERS = 50
WARMUP = 10


def _logits(rows, width, seed=0):
    rng = np.random.default_rng(seed)
    x = np.round(rng.standard_normal((rows, width)) * 16) / 16
    return torch.from_numpy(x.astype(np.float32)).to("xpu")


def _time(fn):
    for _ in range(WARMUP):
        fn()
    torch.xpu.synchronize()
    ts = []
    for _ in range(ITERS):
        a = torch.xpu.Event(enable_timing=True)
        b = torch.xpu.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.xpu.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return float(np.median(ts)), float(np.percentile(ts, 90))


@torch.inference_mode()
def main():
    arm = os.environ.get("VLLM_XPU_TOPK_DETERMINISTIC", "unset")
    top_k = 512
    print("arm,kind,rows,width,median_us,p90_us")
    for rows in (1, 8, 32, 64):
        for width in (8192, 16384, 32768, 65536):
            logits = _logits(rows, width)
            lens = torch.full((rows,), width, dtype=torch.int32, device="xpu")
            idx = torch.empty((rows, top_k), dtype=torch.int32, device="xpu")
            med, p90 = _time(
                lambda: topk_per_row_decode(logits, 1, lens, idx, rows, top_k)
            )
            print(f"{arm},decode,{rows},{width},{med:.1f},{p90:.1f}")
    for rows, width in ((256, 10377), (1024, 10377), (256, 65536)):
        logits = _logits(rows, width)
        starts = torch.zeros(rows, dtype=torch.int32, device="xpu")
        ends = torch.full((rows,), width, dtype=torch.int32, device="xpu")
        idx = torch.empty((rows, top_k), dtype=torch.int32, device="xpu")
        med, p90 = _time(
            lambda: topk_per_row_prefill(logits, starts, ends, idx, rows, top_k)
        )
        print(f"{arm},prefill,{rows},{width},{med:.1f},{p90:.1f}")


if __name__ == "__main__":
    main()
