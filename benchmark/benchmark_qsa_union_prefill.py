# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Microbenchmark of qsa_union_prefill at Qwen4-35B-A3B TP2 shapes (8 query
heads over 1 KV head, head_dim 256, fp8 KV packed K|V per token, page 2112).

--selections: a torch file {"sel": {layer: int16 [S, 512] block ids}} of real
indexer selections (one prompt, -1 padded); the last --rows rows of --layer
are attended. Without it the selections are synthetic.

Prints ms per call (median of --iters) and the tile union sizes (|U| / 512).
"""

import argparse
import time

import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401

HEAD_DIM, PAGE, BUDGET = 256, 2112, 512


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selections", default=None)
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--rows", type=int, default=2112)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tile-rows", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--kv", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    dev = "xpu"
    S = a.context
    if a.selections:
        sel = torch.load(a.selections)["sel"][a.layer][:S].long()
        S = min(S, sel.shape[0])
    else:
        g = torch.Generator().manual_seed(0)
        sel = torch.full((S, BUDGET), -1, dtype=torch.long)
        for p in range(S):
            vis = (p + 1) // 4
            sel[p, : min(vis, BUDGET)] = torch.randperm(vis, generator=g)[:BUDGET]
    rows = min(a.rows, S)
    width = BUDGET * 4 + 3
    idx = torch.full((rows, width + 1), -1, dtype=torch.int32)
    for i, p in enumerate(range(S - rows, S)):
        b = sel[p]
        b = b[b >= 0]
        toks = (b[:, None] * 4 + torch.arange(4)).flatten()
        vis = (p + 1) // 4
        toks = torch.cat([toks, torch.arange(vis * 4, p + 1)])
        idx[i, : toks.numel()] = toks.to(torch.int32)
        idx[i, width] = toks.numel()
    pages = -(-S // PAGE)
    dt = torch.float8_e4m3fn if a.kv == "fp8" else torch.bfloat16
    buf = torch.randn(pages, PAGE, 1, 2 * HEAD_DIM, device=dev).to(dt)
    k, v = buf[..., :HEAD_DIM], buf[..., HEAD_DIM:]
    table = torch.arange(pages, dtype=torch.int32, device=dev).view(1, -1)
    t2r = torch.zeros(rows, dtype=torch.int32, device=dev)
    q = torch.randn(rows, a.heads, HEAD_DIM, device=dev).to(torch.bfloat16)
    gate = torch.randn(rows, a.heads, HEAD_DIM, device=dev).to(torch.bfloat16)
    out = torch.empty_like(q)
    idx = idx.to(dev)
    for tr in a.tile_rows:
        tiles = -(-rows // tr)
        cap = tr * 520
        ws = torch.empty(tiles * (2 * cap + 1), dtype=torch.int32, device=dev)
        args = (out, q, k, v, idx, table, t2r, gate, ws, HEAD_DIM**-0.5, 1.0, tr, None, None)
        for _ in range(3):
            torch.ops._xpu_C.qsa_union_prefill(*args)
        torch.xpu.synchronize()
        times = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            torch.ops._xpu_C.qsa_union_prefill(*args)
            torch.xpu.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        cnt = ws[2 * tiles * cap :].cpu().float()
        ok = cnt[cnt >= 0]
        times.sort()
        print(
            f"tile_rows {tr}: {times[len(times) // 2]:.3f} ms/call (min {times[0]:.3f}) "
            f"rows {rows} context {S} kv {a.kv}; union |U|/512 mean {float(ok.mean()) / BUDGET:.3f} "
            f"max {float(ok.max()) / BUDGET:.3f}; overflow tiles {int((cnt < 0).sum())}"
        )


if __name__ == "__main__":
    main()
