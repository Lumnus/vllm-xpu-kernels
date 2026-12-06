# SPDX-License-Identifier: Apache-2.0
"""The W4A8 MoE workspace (moe_w4a8: one held buffer instead of per-call
temporaries, VLLM_XPU_MOE_W4A8_WORKSPACE). CPU only, no device.

1. Layout: every offset is a multiple of 256, ``g2`` fits the region of
   ``remapped`` and ``g1`` and ends before ``act``, and at each step of
   ``apply`` (unfused, fused, fused epilogue) the tensors alive together do
   not overlap. The engine shape (4096 tokens x top-8, hidden 2048,
   intermediate 512) comes to 5632 B per routed row.
2. ``apply`` and ``_apply_fused`` run end to end on torch references of the
   device ops (the contracts csrc/moe/remap_hidden_states.cpp and
   csrc/moe/moe_gather.cpp implement: the remap fills ``rows_per_expert``
   and packs the owned slots, the gather reads ``g2`` only through the
   slots, a row without one is zero), and the output with the workspace on
   equals the output with it off, bit for bit, with the buffer refilled with
   random bytes before every call (a view read before it is written, or an
   alias of a live tensor, would change a value).
3. After the first call at the largest size, no ``torch.empty`` of 1 MiB or
   more is issued from moe_w4a8 (the same calls with the workspace off issue
   them every call: the defect of the per-call path), and the buffer is
   regrown, with one log line, only by a larger call.

The device ops run in a subprocess so the stand-in extension modules and the
patched ``torch.ops`` never reach this session."""

import json
import os
import subprocess
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _import_moe_w4a8():
    """vllm_xpu_kernels.moe_w4a8, with empty stand-ins for the compiled
    extensions when they are not importable here."""
    try:
        import vllm_xpu_kernels._C  # noqa: F401
        import vllm_xpu_kernels._moe_C  # noqa: F401
        import vllm_xpu_kernels._xpu_C  # noqa: F401
    except ImportError:
        for name in ("_C", "_moe_C", "_xpu_C"):
            sys.modules[f"vllm_xpu_kernels.{name}"] = types.ModuleType(name)
    from vllm_xpu_kernels import moe_w4a8
    return moe_w4a8


# ---------------------------------------------------------------- layout


def _tensors(lay, n, rows, hidden, inter, es):
    """name -> (offset, bytes) of the tensors of one unfused call, and the
    fused ones, as apply / _apply_fused allocate them."""
    umt = min(n, 2048)
    u = {
        "hq": (lay.hq, rows * hidden),
        "hsc": (lay.hsc, rows * 4),
        "remapped": (lay.remapped, n * hidden),
        "sc": (lay.sc, n * 4),
        "unp": (lay.unp, n * 4),
        "g1": (lay.g1, n * 2 * inter * es),
        "act": (lay.act, n * inter * es),
        "q2": (lay.q2, n * inter),
        "asc": (lay.asc, n * 4),
        "asc_glu": (lay.asc, n * (inter // 128 or 1) * 4),
        "g2": (lay.g2, n * hidden * es),
        "meta": (lay.meta, (2 + 3 * umt) * 4),
        "aq_fused": (lay.remapped, n * hidden),
    }
    # (step, tensors alive during it); the step names the line of apply or
    # _apply_fused whose op reads or writes them.
    steps = [
        ("quant_rows(hs)", ["hq", "hsc"]),
        ("remap: reads hq, hsc, writes remapped, sc, unp",
         ["hq", "hsc", "remapped", "sc", "unp"]),
        ("gemm1: reads remapped, sc, writes g1",
         ["remapped", "sc", "g1", "unp"]),
        ("act_func: reads g1, writes act", ["g1", "act", "unp"]),
        ("quant_rows(act): reads act, writes q2, asc",
         ["act", "q2", "asc", "unp"]),
        ("gemm2: reads q2, asc, writes g2", ["q2", "asc", "g2", "unp"]),
        ("gather: reads g2 through unp", ["g2", "unp"]),
        ("fused epilogue gemm1: reads remapped, sc, writes q2, asc_glu",
         ["remapped", "sc", "q2", "asc_glu", "unp"]),
        ("fused epilogue gemm2: reads q2, asc_glu, writes g2",
         ["q2", "asc_glu", "g2", "unp"]),
        ("fused map: writes aq_fused, sc, unp, meta",
         ["aq_fused", "sc", "unp", "meta"]),
        ("fused gemm1: reads aq_fused, sc, meta, writes g1",
         ["aq_fused", "sc", "meta", "g1", "unp"]),
        ("fused silu_quant: reads g1, meta, writes q2, asc",
         ["g1", "meta", "q2", "asc", "unp"]),
        ("fused act_func + quant: g1 -> act -> q2, asc",
         ["g1", "meta", "act", "q2", "asc", "unp"]),
        ("fused gemm2: reads q2, asc, meta, writes g2",
         ["q2", "asc", "meta", "g2", "unp"]),
    ]
    return u, steps


def _layout_report(moe):
    shapes = [
        # (rows, topk, hidden, inter, esize): the engine's, then smaller ones
        (4096, 8, 2048, 512, 2),
        (2048, 8, 2048, 512, 2),
        (256, 8, 2048, 512, 2),
        (1, 8, 2048, 512, 2),
        (1024, 4, 256, 128, 2),
        (33, 4, 256, 128, 2),
        (7, 2, 384, 256, 4),
        (1, 1, 64, 64, 2),
    ]
    failures, totals = [], {}
    for rows, topk, hidden, inter, es in shapes:
        n = rows * topk
        lay = moe.workspace_layout(n, rows, hidden, inter, es)
        tag = (rows, topk, hidden, inter, es)
        for name, off in lay._asdict().items():
            if off % 256:
                failures.append((tag, name, "offset not a multiple of 256"))
        if lay.g2 + n * hidden * es > lay.act:
            failures.append((tag, "g2 runs into act"))
        if lay.g1 < lay.remapped + n * hidden:
            failures.append((tag, "g1 overlaps remapped"))
        if lay.hq != lay.g1:
            failures.append((tag, "hq is not on g1"))
        u, steps = _tensors(lay, n, rows, hidden, inter, es)
        for name, (off, nbytes) in u.items():
            if off + nbytes > lay.total:
                failures.append((tag, name, "outside the buffer"))
        for step, names in steps:
            rngs = sorted((u[x][0], u[x][0] + u[x][1], x) for x in names)
            for (a0, a1, an), (b0, b1, bn) in zip(rngs, rngs[1:]):
                if b0 < a1 and a1 > a0 and b1 > b0:
                    failures.append((tag, step, f"{an} overlaps {bn}"))
        totals[str(tag)] = lay.total
    return failures, totals


# ------------------------------------------------------- the device ops


def _run_cases():
    import logging

    import torch

    def ref(fn):
        return fn

    def plan(topk_ids, expert_map, total, n_local):
        loc = []
        for g in topk_ids.reshape(-1).tolist():
            if g < 0 or g >= total:
                loc.append(-1)
                continue
            x = g if expert_map is None else int(expert_map[g])
            loc.append(x if 0 <= x < n_local else -1)
        counts = [0] * n_local
        for x in loc:
            if x >= 0:
                counts[x] += 1
        base, run = [], 0
        for c in counts:
            base.append(run)
            run += c
        return loc, counts, base

    def qrows(x):
        xf = x.float()
        s = (xf.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-10)
        return torch.round(xf / s).clamp_(-128, 127).to(torch.int8), s

    @ref
    def remap(hidden_states, hidden_states_scales, remapped_hidden_states,
              remapped_hidden_states_scales, expert_map, rows_per_expert,
              unpermuted_row_to_permuted_row, topk_ids, total_experts_num,
              local_experts_num, expert_scale_desc=None):
        topk = topk_ids.shape[1]
        loc, counts, base = plan(topk_ids, expert_map, total_experts_num,
                                 local_experts_num)
        rows_per_expert.zero_()
        rows_per_expert.add_(torch.tensor(counts, dtype=torch.int32))
        seen = [0] * local_experts_num
        src = hidden_states.view(torch.uint8)
        dst = remapped_hidden_states.view(torch.uint8)
        unp = unpermuted_row_to_permuted_row.view(-1)
        for slot, x in enumerate(loc):
            if x < 0:
                unp[slot] = -1
                continue
            row = base[x] + seen[x]
            seen[x] += 1
            unp[slot] = row
            dst[row] = src[slot // topk]
            remapped_hidden_states_scales[row] = hidden_states_scales[slot //
                                                                      topk]

    def dequant_int4(w, s):
        b = w.view(torch.uint8).to(torch.int32)
        lo, hi = b & 0xF, (b >> 4) & 0xF
        v = torch.stack([lo, hi], dim=-1).reshape(w.shape[0], -1)
        v = torch.where(v >= 8, v - 16, v).float()
        return v * s.float().repeat_interleave(128, dim=-1)

    def gemm_rows(a, a_scale, w, w_scale, bias, counts, k):
        """float32 [sum(counts), N] of the rows the counts assign."""
        a_scale = a_scale.reshape(a.shape[0], -1)
        ys, start = [], 0
        for e, rows in enumerate(counts):
            if rows == 0:
                continue
            x = a[start:start + rows].float()
            sc = a_scale[start:start + rows].float()
            x = x * (sc if sc.shape[1] == 1 else sc.repeat_interleave(
                k // sc.shape[1], dim=1))
            y = x @ dequant_int4(w[e], w_scale[e]).t()
            if bias is not None:
                y = y + bias[e].float()
            ys.append(y)
            start += rows
        return torch.cat(ys) if ys else torch.zeros((0, w.shape[1]))

    @ref
    def grouped_gemm_w4a8(a, a_scale, w, w_scale, bias, d, rows_per_expert,
                          n, k, num_experts, tile=None):
        y = gemm_rows(a, a_scale, w, w_scale, bias, rows_per_expert.tolist(),
                      k)
        d[:y.shape[0]] = y.to(d.dtype)

    @ref
    def glu_gemm(a, a_scale, w, w_scale, bias, aq, asc, rows_per_expert,
                 inter, hidden, num_experts):
        y = gemm_rows(a, a_scale, w, w_scale, bias, rows_per_expert.tolist(),
                      hidden)
        act = torch.nn.functional.silu(y[:, :inter]) * y[:, inter:]
        g = act.view(act.shape[0], inter // 128, 128)
        s = (g.abs().amax(dim=2) / 127.0).clamp_min(1e-10)
        q = torch.round(g / s.unsqueeze(2)).clamp_(-128, 127).to(torch.int8)
        aq[:y.shape[0]] = q.view(y.shape[0], inter)
        asc[:y.shape[0]] = s

    @ref
    def act_func(out, g1):
        inter = out.shape[1]
        gate, up = g1[:, :inter].float(), g1[:, inter:].float()
        out.copy_((torch.nn.functional.silu(gate) * up).to(out.dtype))

    @ref
    def moe_gather(output, g2, topk_weights, unp, num_experts):
        for t in range(output.shape[0]):
            acc = torch.zeros(output.shape[1], dtype=torch.float32)
            for k, row in enumerate(unp[t].tolist()):
                if row == -1:
                    continue
                acc += g2[row].float() * topk_weights[t, k].float()
            output[t] = acc.to(output.dtype)

    # The fused decode ops: the map writes the tile table into ws (total
    # rows, then the expert offsets) and the GEMMs read it from there.
    @ref
    def route_quant(hs, topk_ids, expert_map, aq, asc, unp, rows_per_expert,
                    ws, total_experts_num, local_experts_num, tile_m):
        topk = topk_ids.shape[1]
        loc, counts, base = plan(topk_ids, expert_map, total_experts_num,
                                 local_experts_num)
        assert ws.numel() >= 3 + local_experts_num, ws.numel()
        rows_per_expert.zero_()
        rows_per_expert.add_(torch.tensor(counts, dtype=torch.int32))
        ws[0] = sum(counts)
        ws[2:3 + local_experts_num] = torch.tensor(
            base + [sum(counts)], dtype=torch.int32)
        q, s = qrows(hs)
        seen = [0] * local_experts_num
        flat = unp.view(-1)
        for slot, x in enumerate(loc):
            if x < 0:
                flat[slot] = -1
                continue
            row = base[x] + seen[x]
            seen[x] += 1
            flat[slot] = row
            aq[row] = q[slot // topk]
            asc[row] = s[slot // topk, 0]

    @ref
    def tile_gemm(a, a_scale, w, w_scale, bias, d, ws, n, k, tile_m):
        e_n = w.shape[0]
        offs = ws[2:3 + e_n].tolist()
        counts = [offs[i + 1] - offs[i] for i in range(e_n)]
        assert sum(counts) == int(ws[0]), "tile table overwritten"
        y = gemm_rows(a, a_scale, w, w_scale, bias, counts, k)
        d[:y.shape[0]] = y.to(d.dtype)

    @ref
    def silu_quant(g1, q2, s2, ws):
        total = int(ws[0])
        inter = q2.shape[1]
        act = (torch.nn.functional.silu(g1[:total, :inter].float()) *
               g1[:total, inter:].float())
        q, s = qrows(act)
        q2[:total] = q
        s2[:total] = s[:, 0]

    moe_ns = types.SimpleNamespace(remap_hidden_states=remap,
                                   moe_gather=moe_gather)
    xpu_ns = types.SimpleNamespace(
        cutlass_grouped_gemm_w4a8=grouped_gemm_w4a8,
        cutlass_grouped_gemm_w4a8_silu_quant=glu_gemm,
        moe_w4a8_route_quant=route_quant,
        moe_w4a8_tile_gemm=tile_gemm,
        moe_w4a8_silu_mul_quant=silu_quant)

    class COps:
        """``torch.ops._C``: no per-token int8 quant op, so quant_rows takes
        its torch path."""

        def __getattr__(self, name):
            raise AttributeError(name)

    c_ns = COps()
    real_getattr = type(torch.ops).__getattr__

    class Ops(type(torch.ops)):

        def __getattr__(self, name):
            if name == "_moe_C":
                return moe_ns
            if name == "_xpu_C":
                return xpu_ns
            if name == "_C":
                return c_ns
            return real_getattr(self, name)

    for name in ("_C", "_moe_C", "_xpu_C"):
        torch.ops.__dict__.pop(name, None)
    torch.ops.__class__ = Ops
    moe = _import_moe_w4a8()
    moe._OP = moe._GLU = moe._FOPS = None

    # ------------------------------------------------------ the probes
    big, small = [], []  # bytes of each torch.empty issued from moe_w4a8
    real_empty = torch.empty

    def empty(*args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") == moe.__name__:
            shape = args[0] if args else kwargs.get("size", ())
            numel = shape if isinstance(shape, int) else 1
            if not isinstance(shape, int):
                for d in shape:
                    numel *= d
            dt = kwargs.get("dtype", torch.float32)
            nbytes = numel * real_empty((), dtype=dt, device="meta"
                                        ).element_size()
            (big if nbytes >= 1 << 20 else small).append(nbytes)
        return real_empty(*args, **kwargs)

    class LogCount(logging.Handler):

        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            if "workspace" in record.getMessage():
                self.lines.append(record.getMessage())

    log = LogCount()
    logging.getLogger("vllm_xpu_kernels").addHandler(log)

    # ------------------------------------------------------- the inputs
    hidden, inter, topk, n_exp = 256, 128, 4, 8
    gen = torch.Generator().manual_seed(11)
    poison_gen = torch.Generator().manual_seed(5)

    def make_impl(n_local, ep_size, expert_map):
        total = expert_map.shape[0] if expert_map is not None else n_local
        return types.SimpleNamespace(
            n_experts_per_token=topk, inter_size=inter, num_experts=n_local,
            ep_size=ep_size, expert_map=expert_map, total_experts_num=total,
            local_experts_num=n_local,
            w13=torch.randint(-128, 128, (n_local, 2 * inter, hidden // 2),
                              dtype=torch.int8, generator=gen),
            w2=torch.randint(-128, 128, (n_local, hidden, inter // 2),
                             dtype=torch.int8, generator=gen),
            gemm1_wei_scales=(torch.rand(
                (n_local, 2 * inter, hidden // 128), generator=gen) /
                              64).to(torch.bfloat16),
            gemm2_wei_scales=(torch.rand(
                (n_local, hidden, inter // 128), generator=gen) /
                              64).to(torch.bfloat16),
            w13_bias=None, w2_bias=None, act_func=act_func)

    def routed(m, n_global, pad):
        a = (torch.randn((m + pad, hidden), generator=gen) / 8).to(
            torch.bfloat16)
        a[m:] = float("nan")
        logits = torch.randn((m + pad, n_global), generator=gen)
        w, ids = torch.topk(logits.softmax(-1), topk, dim=-1)
        ids = ids.to(torch.int32)
        ids[::3, 1] = -1
        ids[m:] = -1
        return a, w, ids

    emap = torch.full((2 * n_exp, ), -1, dtype=torch.int32)
    emap[n_exp:] = torch.arange(n_exp, dtype=torch.int32)
    impl_ep1 = make_impl(n_exp, 1, None)
    impl_ep2 = make_impl(n_exp, 2, emap)

    def call(impl, a, w, ids, mode, ws_on, **kw):
        moe._WORKSPACE = ws_on
        moe._FUSED = mode
        out = torch.full_like(a, 3.0)
        rpe = torch.full((impl.num_experts, ), 7, dtype=torch.int32)
        if ws_on:
            for buf in moe._WS.values():  # random bytes in every slot
                buf.copy_(torch.randint(0, 256, (buf.numel(), ),
                                        dtype=torch.uint8,
                                        generator=poison_gen))
        del big[:], small[:]
        torch.empty = empty
        try:
            moe.apply(impl, out, a, w, ids, rows_per_expert=rpe, **kw)
        finally:
            torch.empty = real_empty
        return out, rpe, list(big), list(small)

    report = {"equal": {}, "alloc_on": [], "alloc_off": [], "finite": True}

    def compare(name, impl, a, w, ids, mode, **kw):
        off = call(impl, a, w, ids, mode, False, **kw)
        on = call(impl, a, w, ids, mode, True, **kw)
        ok = (torch.equal(on[0], off[0]) and torch.equal(on[1], off[1]))
        report["equal"][name] = bool(ok)
        report["finite"] &= bool(torch.isfinite(on[0].float()).all())
        return on, off

    # The largest call first: it sizes the buffer (the memory profile's run).
    a, w, ids = routed(1024, n_exp, 3)
    (on, off) = compare("unfused-m1024", impl_ep1, a, w, ids, 0)
    report["first_call_big"] = len(on[2])
    report["off_big_per_call"] = len(off[2])
    report["growth_lines_after_first"] = len(log.lines)
    # Then calls of every smaller size and kind.
    for m in (512, 33, 7, 1, 1024, 300):
        a, w, ids = routed(m, n_exp, 3)
        on, off = compare(f"unfused-m{m}", impl_ep1, a, w, ids, 0)
        report["alloc_on"].append(len(on[2]))
        report["alloc_off"].append(len(off[2]))
        a, w, ids = routed(m, 2 * n_exp, 3)
        compare(f"unfused-ep2-m{m}", impl_ep2, a, w, ids, 0)
        xq = qrows(a)
        compare(f"unfused-xq-m{m}", impl_ep2, a, w, ids, 0, x_q=xq)
        compare(f"unfused-glu-m{m}", impl_ep1, *routed(m, n_exp, 3)[:3], 0,
                fused_act=True)
    report["growth_lines_after_smaller"] = len(log.lines)
    # Fused decode ops (n <= 2048): both modes, EP off and on, x_q, and a
    # call mix that goes from the fused path to the unfused one and back.
    for mode in (1, 2):
        for m in (512, 33, 7, 1):
            a, w, ids = routed(m, n_exp, 3)
            on, off = compare(f"fused{mode}-m{m}", impl_ep1, a, w, ids, mode)
            report["alloc_on"].append(len(on[2]))
            a, w, ids = routed(m, 2 * n_exp, 3)
            compare(f"fused{mode}-ep2-m{m}", impl_ep2, a, w, ids, mode)
            compare(f"fused{mode}-xq-m{m}", impl_ep2, a, w, ids, mode,
                    x_q=qrows(a))
    a, w, ids = routed(1024, n_exp, 3)
    on, _ = compare("fused-then-unfused-m1024", impl_ep1, a, w, ids, 1)
    report["alloc_on"].append(len(on[2]))
    report["growth_lines_after_mix"] = len(log.lines)
    # A larger call regrows the buffer, once.
    a, w, ids = routed(1500, n_exp, 3)
    on, _ = compare("unfused-m1500", impl_ep1, a, w, ids, 0)
    report["regrow_big"] = len(on[2])
    report["growth_lines_after_larger"] = len(log.lines)
    a, w, ids = routed(1024, n_exp, 3)
    on, _ = compare("unfused-m1024-again", impl_ep1, a, w, ids, 0)
    report["alloc_after_regrow"] = len(on[2])
    report["growth_lines_final"] = len(log.lines)
    report["buffers"] = len(moe._WS)
    layout_failures, totals = _layout_report(moe)
    report["layout_failures"] = [str(x) for x in layout_failures]
    report["layout_totals"] = totals
    return report


def _main(argv):
    if "--enabled" in argv:
        moe = _import_moe_w4a8()
        print("ENABLED", moe.workspace_enabled())
        return
    report = _run_cases()
    print("WS-REPORT " + json.dumps(report))


def _subprocess(args, **env_extra):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("VLLM_XPU_MOE_W4A8_WORKSPACE", None)
    env.pop("VLLM_XPU_W4A8_STOCK_PREP", None)
    env.update(env_extra)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    run = subprocess.run([sys.executable, "-P",
                          os.path.abspath(__file__)] + args, env=env,
                         capture_output=True, text=True, timeout=3000)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    return run.stdout


@pytest.fixture(scope="module")
def report():
    pytest.importorskip("torch")
    out = _subprocess([])
    line = [x for x in out.splitlines() if x.startswith("WS-REPORT ")]
    assert line, out[-2000:]
    return json.loads(line[0][len("WS-REPORT "):])


def test_layout_offsets_aligned_and_live_ranges_disjoint(report):
    assert report["layout_failures"] == []


def test_layout_engine_shape(report):
    # 4096 tokens x top-8: 5632 B per routed row (fp8 remapped + g1 share
    # the 128 MiB g2 region at 4096 B, act 1024 B, q2 512 B) and a few
    # small scale vectors.
    total = report["layout_totals"]["(4096, 8, 2048, 512, 2)"]
    n = 4096 * 8
    assert 5632 * n <= total <= 5632 * n + (1 << 20)


def test_workspace_on_equals_off_bit_for_bit(report):
    bad = [k for k, ok in report["equal"].items() if not ok]
    assert bad == []
    assert len(report["equal"]) >= 50 and report["finite"]


def test_off_path_allocates_per_call(report):
    # Without the workspace each call issues the temporaries (remapped, g1,
    # act, g2 are 1 MiB or more at 1024 tokens x top-4): the per-call path.
    assert report["off_big_per_call"] >= 4
    assert report["alloc_off"][0] >= 1  # the 512-token call: g1, g2 at 1 MiB+


def test_no_big_allocation_after_first_call_at_max(report):
    assert report["first_call_big"] == 1  # the buffer itself
    assert report["alloc_on"] and set(report["alloc_on"]) == {0}
    assert report["alloc_after_regrow"] == 0


def test_buffer_grows_only_for_a_larger_call_with_one_log_line(report):
    assert report["growth_lines_after_first"] == 1
    assert report["growth_lines_after_smaller"] == 1
    assert report["growth_lines_after_mix"] == 1
    assert report["regrow_big"] == 1
    assert report["growth_lines_after_larger"] == 2
    assert report["growth_lines_final"] == 2
    assert report["buffers"] == 1  # one (device, dtype)


def test_env_switch_default_on_and_off():
    assert "ENABLED True" in _subprocess(["--enabled"])
    for off in ("0", "false", "OFF", "no"):
        assert "ENABLED False" in _subprocess(
            ["--enabled"], VLLM_XPU_MOE_W4A8_WORKSPACE=off)
    assert "ENABLED True" in _subprocess(["--enabled"],
                                         VLLM_XPU_MOE_W4A8_WORKSPACE="1")


if __name__ == "__main__":
    _main(sys.argv)
