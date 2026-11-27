# SPDX-License-Identifier: Apache-2.0
"""Device test of top_k_per_row's deterministic order on BMG-G31.

The switch is read once per process, so run this file on its own:

    VLLM_XPU_TOPK_DETERMINISTIC=1 pytest -q tests/test_topk_per_row_det.py

Each launch is repeated and must give the same indices in the same order, equal
to the contract of the CPU model (tests/test_topk_per_row_det_cpu.py): the topK
largest, ties at the cut by the lower column, ascending columns.
"""

import os

import numpy as np
import pytest
import torch

if os.environ.get("VLLM_XPU_TOPK_DETERMINISTIC") != "1":
    pytest.skip(
        "needs VLLM_XPU_TOPK_DETERMINISTIC=1 in this process",
        allow_module_level=True,
    )
if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
    pytest.skip("needs an XPU device", allow_module_level=True)
pytest.importorskip("vllm_xpu_kernels._C")

from tests.register_ops import topk_per_row_decode, topk_per_row_prefill  # noqa: E402
from tests.test_topk_per_row_det_cpu import contract, int8_like_row  # noqa: E402

REPEATS = 4


def _rows(num_rows: int, width: int, levels: int, seed: int):
    rng = np.random.default_rng(seed)
    lens = rng.integers(width // 2, width + 1, num_rows)
    lens[0] = width
    host = np.full((num_rows, width), -np.inf, dtype=np.float32)
    for r, n in enumerate(lens):
        host[r, :n] = int8_like_row(int(n), rng, levels)
    return host, lens.astype(np.int32)


def _check(host, lens, runs, top_k):
    for got in runs[1:]:
        torch.testing.assert_close(got, runs[0], rtol=0, atol=0)
    out = runs[0].cpu().numpy()
    for r, n in enumerate(lens):
        want = contract(host[r, :n], top_k) if n > top_k else np.arange(n)
        np.testing.assert_array_equal(out[r, : want.size], want, err_msg=f"row {r}")


@pytest.mark.parametrize("num_rows", [1, 8, 32, 64])
@pytest.mark.parametrize("width", [6144, 10_377, 65_536, 131_072])
@pytest.mark.parametrize("levels", [2, 16])
@pytest.mark.parametrize("top_k", [512, 2048])
@torch.inference_mode()
def test_decode_repeats(num_rows, width, levels, top_k):
    host, lens = _rows(num_rows, width, levels, seed=num_rows + width)
    logits = torch.from_numpy(host).to("xpu")
    seq_lens = torch.from_numpy(lens).to("xpu")
    runs = []
    for _ in range(REPEATS):
        idx = torch.empty((num_rows, top_k), dtype=torch.int32, device="xpu")
        topk_per_row_decode(logits, 1, seq_lens, idx, num_rows, top_k)
        runs.append(idx)
    torch.xpu.synchronize()
    _check(host, lens, runs, top_k)


@pytest.mark.parametrize("num_rows", [16, 256])
@pytest.mark.parametrize("width", [10_377, 65_536])
@torch.inference_mode()
def test_prefill_repeats(num_rows, width):
    top_k = 512
    host, lens = _rows(num_rows, width, 16, seed=7 + num_rows)
    logits = torch.from_numpy(host).to("xpu")
    starts = torch.zeros(num_rows, dtype=torch.int32, device="xpu")
    ends = torch.from_numpy(lens).to("xpu")
    runs = []
    for _ in range(REPEATS):
        idx = torch.empty((num_rows, top_k), dtype=torch.int32, device="xpu")
        topk_per_row_prefill(logits, starts, ends, idx, num_rows, top_k)
        runs.append(idx)
    torch.xpu.synchronize()
    _check(host, lens, runs, top_k)
