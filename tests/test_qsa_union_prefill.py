# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""qsa_union_prefill on an XPU device against each row's own-selection
attention (attn2's contract: BF16 output, then the FP32 sigmoid gate).

The kernels' host test on a SYCL CPU device is tests/sycl_cpu/."""

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401

HEAD_DIM, PAGE = 256, 64

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="needs an XPU"
)


def _case(kv, group, hkv, tile_rows, width=2051, ctx=(9000, 5000), nrow=(40, 25), seed=0):
    g = torch.Generator().manual_seed(seed)
    hq = group * hkv
    rows = sum(nrow)
    pages_needed = sum(-(-c // PAGE) for c in ctx)
    pages = pages_needed + 8
    table_width = max(-(-c // PAGE) for c in ctx)
    q = torch.randn(rows, hq, HEAD_DIM, generator=g).to(torch.bfloat16)
    gate = (3 * torch.randn(rows, hq, HEAD_DIM, generator=g)).to(torch.bfloat16)
    ks = vs = None
    if kv == "bf16":
        k = torch.randn(pages, PAGE, hkv, HEAD_DIM, generator=g).to(torch.bfloat16)
        v = torch.randn(pages, PAGE, hkv, HEAD_DIM, generator=g).to(torch.bfloat16)
    elif kv == "fp8":
        k = torch.randn(pages, PAGE, hkv, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
        v = torch.randn(pages, PAGE, hkv, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
    else:
        k = torch.randint(-127, 128, (pages, PAGE, hkv, HEAD_DIM), generator=g, dtype=torch.int8)
        v = torch.randint(-127, 128, (pages, PAGE, hkv, HEAD_DIM), generator=g, dtype=torch.int8)
        ks = 0.002 + 0.004 * torch.rand(pages, PAGE, hkv, generator=g)
        vs = 0.002 + 0.004 * torch.rand(pages, PAGE, hkv, generator=g)
    perm = torch.randperm(pages, generator=g).to(torch.int32)
    table = torch.full((len(ctx), table_width), -1, dtype=torch.int32)
    used = 0
    for r, c in enumerate(ctx):
        n = -(-c // PAGE)
        table[r, :n] = perm[used : used + n]
        used += n
    budget = (width - 3) // 4
    idx = torch.full((rows, width + 1), -1, dtype=torch.int32)
    t2r = torch.empty(rows, dtype=torch.int32)
    row = 0
    for r, (c, n) in enumerate(zip(ctx, nrow)):
        shared = torch.randperm(c // 4, generator=g)
        for i in range(n):
            pos = c - n + i
            t2r[row] = r
            vis = (pos + 1) // 4
            # most of a row's blocks come from a ranking its neighbours share
            mine = torch.randperm(vis, generator=g)[: budget // 4]
            ranked = shared[shared < vis][: budget]
            blocks = torch.unique(torch.cat([ranked[: budget - mine.numel()], mine]))[:budget]
            toks = (blocks[:, None] * 4 + torch.arange(4)).flatten()
            toks = torch.cat([toks, torch.arange(vis * 4, pos + 1)])
            toks = toks[torch.randperm(toks.numel(), generator=g)]
            idx[row, : toks.numel()] = toks.to(torch.int32)
            idx[row, width] = toks.numel()
            row += 1
    return dict(q=q, gate=gate, k=k, v=v, ks=ks, vs=vs, table=table, t2r=t2r, idx=idx,
                width=width, tile_rows=tile_rows)


def _reference(c, softmax_scale, output_scale):
    q, k, v = c["q"].float(), c["k"].float(), c["v"].float()
    rows, hq, _ = q.shape
    hkv = k.shape[2]
    group = hq // hkv
    out = torch.zeros(rows, hq, HEAD_DIM)
    for row in range(rows):
        n = min(int(c["idx"][row, c["width"]]), c["width"])
        toks = c["idx"][row, :n].long()
        toks = toks[toks >= 0]
        pages = c["table"][int(c["t2r"][row]), toks // PAGE].long()
        for h in range(hq):
            kvh = h // group
            keys = k[pages, toks % PAGE, kvh]
            vals = v[pages, toks % PAGE, kvh]
            s = q[row, h] @ keys.T
            if c["ks"] is not None:
                s = s * c["ks"][pages, toks % PAGE, kvh]
                vals = vals * c["vs"][pages, toks % PAGE, kvh][:, None]
            p = torch.softmax(s * softmax_scale, -1)
            o = (p @ vals * output_scale).to(torch.bfloat16).float()
            out[row, h] = o * torch.sigmoid(c["gate"][row, h].float())
    return out


@pytest.mark.parametrize(
    "kv,group,hkv,tile_rows",
    [("fp8", 8, 1, 4), ("fp8", 8, 1, 8), ("bf16", 8, 1, 4), ("int8", 12, 1, 4),
     ("int8", 12, 1, 8), ("fp8", 4, 2, 4)],
)
def test_union_prefill_matches_own_selection(kv, group, hkv, tile_rows):
    c = _case(kv, group, hkv, tile_rows, seed=hash((kv, group, tile_rows)) % 1000)
    dev = "xpu"
    tiles = -(-c["q"].shape[0] // tile_rows)
    ws = torch.empty(tiles * (2 * tile_rows * 520 + 1), dtype=torch.int32, device=dev)
    out = torch.full_like(c["q"], float("nan"), device=dev)
    scale = HEAD_DIM**-0.5
    torch.ops._xpu_C.qsa_union_prefill(
        out, c["q"].to(dev), c["k"].to(dev), c["v"].to(dev), c["idx"].to(dev),
        c["table"].to(dev), c["t2r"].to(dev), c["gate"].to(dev), ws, scale, 0.75,
        tile_rows,
        None if c["ks"] is None else c["ks"].to(dev),
        None if c["vs"] is None else c["vs"].to(dev),
    )
    torch.xpu.synchronize()
    ref = _reference(c, scale, 0.75)
    torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=2e-2)
    # determinism: a second call gives the same bits
    out2 = torch.empty_like(out)
    torch.ops._xpu_C.qsa_union_prefill(
        out2, c["q"].to(dev), c["k"].to(dev), c["v"].to(dev), c["idx"].to(dev),
        c["table"].to(dev), c["t2r"].to(dev), c["gate"].to(dev), ws, scale, 0.75,
        tile_rows,
        None if c["ks"] is None else c["ks"].to(dev),
        None if c["vs"] is None else c["vs"].to(dev),
    )
    assert torch.equal(out, out2)
