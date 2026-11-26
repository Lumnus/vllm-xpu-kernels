# SPDX-License-Identifier: Apache-2.0
"""The spec-decode fast path forwards the caller's ``num_splits_kv`` to the
paged decode kernel (SPEC_DECODE_NUM_SPLITS), and without one keeps passing
None, so the kernel's get_num_splits picks as before. CPU only: the FA op is
replaced by a stand-in that records its arguments; it runs in a subprocess so
the stand-in never reaches this session.

Cases: verify rows of 2-16 query tokens (the fast path) with and without a
count, a decode batch (one query token, the decode path) with and without a
count, and padding rows past the last query."""

import os
import subprocess
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
HEADS, HKV, DIM, BLOCK = 4, 1, 8, 64
# positions in torch.ops._vllm_fa2_C.varlen_fwd's argument list
MAX_SEQLEN_Q, NUM_SPLITS = 10, 25


def _check():
    import torch
    try:
        import vllm_xpu_kernels._vllm_fa2_C  # noqa: F401
    except ImportError:
        sys.modules["vllm_xpu_kernels._vllm_fa2_C"] = types.ModuleType("x")
    from vllm_xpu_kernels import flash_attn_interface as fai

    seen = []

    def varlen_fwd(*args, **kwargs):
        seen.append((args[MAX_SEQLEN_Q], args[NUM_SPLITS], args[4].numel()))
        return args[3], None

    fai.torch.ops._vllm_fa2_C.varlen_fwd = varlen_fwd

    def call(q_lens, pad, num_splits_kv):
        batch = len(q_lens)
        cu = torch.zeros(batch + 1, dtype=torch.int32)
        cu[1:] = torch.cumsum(torch.tensor(q_lens), 0)
        total = int(cu[-1]) + pad
        q = torch.randn(total, HEADS, DIM)
        k = v = torch.zeros(8, BLOCK, HKV, DIM)
        kw = {} if num_splits_kv is None else {"num_splits_kv": num_splits_kv}
        seen.clear()
        fai.flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q=max(q_lens),
            cu_seqlens_q=cu,
            max_seqlen_k=262144,
            seqused_k=torch.full((batch, ), 3000, dtype=torch.int32),
            block_table=torch.zeros(batch, 8, dtype=torch.int32),
            causal=True,
            out=torch.empty_like(q),
            **kw,
        )
        assert len(seen) == 1
        return seen[0], total

    cases = 0
    for q_lens, pad in [([8], 0), ([8, 8, 8, 8], 0), ([3, 8], 5), ([16], 0),
                        ([2], 0), ([1, 1, 1], 0), ([1], 0)]:
        for splits in (None, 1, 4, 32):
            (max_q, got, cu_rows), total = call(q_lens, pad, splits)
            assert got == splits, (q_lens, splits, got)
            if max(q_lens) > 1:
                # the fast path: one decode query per row, padding included
                assert max_q == 1 and cu_rows == total + 1
            cases += 1
    assert fai.SPEC_DECODE_NUM_SPLITS is True
    print(f"cases {cases}: num_splits_kv reaches the kernel on the fast path "
          f"and the decode path; None stays None")


@pytest.mark.skipif(sys.platform != "linux", reason="CPU check")
def test_spec_decode_forwards_num_splits_kv():
    r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                       cwd="/",
                       env={
                           **os.environ, "PYTHONPATH": ROOT
                       },
                       capture_output=True,
                       text=True,
                       timeout=600)
    print(r.stdout)
    assert r.returncode == 0, r.stderr[-4000:] + r.stdout


if __name__ == "__main__":
    _check()
