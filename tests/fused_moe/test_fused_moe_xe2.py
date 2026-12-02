# SPDX-License-Identifier: Apache-2.0
import gc

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.ops.fp8_quant_op import scaled_fp8_quant
from tests.utils import format_tc, run_with_xpu_graph, seed_everything
from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or
    (not torch.ops._xpu_C.is_bmg(0) and not torch.ops._xpu_C.is_pvc(0)),
    reason="XE2 CUTLASS tests only run on BMG or PVC.")

DEVICE = "xpu"

# shape for Llama-4-scout
FUSED_MOE_MNK_FACTORS = [
    (1, 5120, 8192),
    (4, 5120, 8192),
    (16, 5120, 8192),
    (8192, 5120, 8192),
]
NUM_EXPERTS = [16]
TOP_KS = [1]
EP_RANK = [0, 1, 2, 3]
EP_SIZE = [4]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "m,n,k": [(1, 256, 128)],
        "e": [2],
        "topk": [1],
        "dtype": [torch.bfloat16],
        "has_bias": [True],
    },
}


def dequantize_uint4(qweight, scales, group_size):
    import numpy as np
    k = qweight.shape[1] * 2
    n = qweight.shape[0]
    unpack_idx = np.array([0, 1])
    data = qweight[:, [i // 2 for i in range(k)]]
    shift = (torch.tensor(unpack_idx[[i % 2 for i in range(k)]],
                          dtype=torch.int32,
                          device="xpu")[None, :].expand([n, -1]) * 4)
    dst_data = (data >> shift) & 0xF
    expand_scales = scales[:, [i // group_size for i in range(k)]]
    weight_16 = (dst_data - 8) * expand_scales

    return weight_16.to(scales.dtype)


def dequantize_mxfp4(qweight, scales, group_size, dtype):
    import numpy as np
    k = qweight.shape[1] * 2
    n = qweight.shape[0]
    unpack_idx = np.array([0, 1])
    data = qweight[:, [i // 2 for i in range(k)]]
    shift = (torch.tensor(unpack_idx[[i % 2 for i in range(k)]],
                          dtype=torch.int32,
                          device="xpu")[None, :].expand([n, -1]) * 4)
    dst_data = (data >> shift) & 0xF

    table = torch.tensor([
        +0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
                         dtype=dtype,
                         device="xpu")
    dst_data = table[dst_data]
    expand_scales = scales[:, [i // group_size for i in range(k)]]
    dst_scale = (expand_scales.to(torch.int32) << 7).to(torch.uint16).view(
        torch.bfloat16).to(dtype)
    weight_16 = dst_data * dst_scale

    return weight_16.to(dtype)


def ref_fused_moe(x,
                  w13,
                  w13_bias,
                  w2,
                  w2_bias,
                  flat_expert_weights,
                  flat_expert_indices,
                  num_per_tok,
                  activation,
                  num_experts,
                  ep_rank=0,
                  ep_size=1,
                  gemm1_clamp_limit=None):
    if activation == "silu":
        act_fn = torch.nn.SiLU()
        linear_fn = lambda up: up
    elif activation == "situ":

        def situ(gate):
            return 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)

        def situ_linear(up):
            return 25.0 * torch.tanh(up / 25.0)

        act_fn = situ
        linear_fn = situ_linear
    else:
        raise ValueError(f"Unsupported reference activation: {activation}")

    expert_start_id = num_experts * ep_rank
    expert_end_id = expert_start_id + num_experts
    expert_cache = torch.zeros_like(x)
    idxs = flat_expert_indices.argsort()
    counts = flat_expert_indices.bincount().cpu().numpy()
    tokens_per_expert = counts.cumsum()
    token_idxs = idxs // num_per_tok
    for expert_id, end_idx in enumerate(tokens_per_expert):
        start_idx = 0 if expert_id == 0 else tokens_per_expert[expert_id - 1]
        if (start_idx == end_idx) or (expert_id
                                      < expert_start_id) or (expert_id
                                                             >= expert_end_id):
            continue
        exp_token_idxs = token_idxs[start_idx:end_idx]
        expert_tokens = x[exp_token_idxs]

        expert_w13 = w13[expert_id, :, :]
        w1, w3 = torch.split(expert_w13,
                             int(list(expert_w13.shape)[0] / 2),
                             dim=0)
        if w13_bias is not None:
            w1_bias, w3_bias = w13_bias[expert_id, :].chunk(2)
        gemm1 = (expert_tokens.to(torch.float32) @ w1.T.to(torch.float32))
        if w13_bias is not None:
            gemm1 += w1_bias.to(torch.float32)
        up = (expert_tokens.to(torch.float32) @ w3.T.to(torch.float32))
        if w13_bias is not None:
            up += w3_bias.to(torch.float32)
        if gemm1_clamp_limit is not None and gemm1_clamp_limit > 0:
            gemm1.clamp_(max=gemm1_clamp_limit)
            up.clamp_(min=-gemm1_clamp_limit, max=gemm1_clamp_limit)
        gate = act_fn(gemm1)
        up = linear_fn(up)
        expert_out = ((gate * up) @ w2[expert_id, :, :].T.to(torch.float32))
        if w2_bias is not None:
            expert_out += w2_bias[expert_id, :].to(torch.float32)
        expert_out = expert_out.to(x.dtype)
        expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
        expert_cache.scatter_reduce_(0,
                                     exp_token_idxs.view(-1, 1).repeat(
                                         1, x.shape[-1]),
                                     expert_out,
                                     reduce='sum')

    return expert_cache


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("w_dtype",
                         [torch.float8_e5m2, torch.float8_e4m3fn, None],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("activation", ["silu", "situ"])
@pytest.mark.parametrize("use_graph", [False, True])
def test_fused_moe(m, n, k, e, topk, dtype, w_dtype, has_bias, activation,
                   use_graph):
    seed_everything(7)

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = torch.randn((num_experts, 2 * intermediate_size, hidden_size),
                      device=DEVICE,
                      dtype=dtype) / 16
    w2 = torch.randn((num_experts, hidden_size, intermediate_size),
                     device=DEVICE,
                     dtype=dtype) / 16
    ref_a = a.clone()

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    if w_dtype is not None:
        w13_fp8 = torch.empty_like(w13, dtype=w_dtype)
        w2_fp8 = torch.empty_like(w2, dtype=w_dtype)

        # scale
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w13_scales = torch.pow(2.0, random_exponents.float())
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w2_scales = torch.pow(2.0, random_exponents.float())

        for i in range(num_experts):
            w13_fp8[i], _ = scaled_fp8_quant(w13[i],
                                             w13_scales[i].to(torch.float32),
                                             False,
                                             False,
                                             fp8_dtype=w_dtype)
            w2_fp8[i], _ = scaled_fp8_quant(w2[i],
                                            w2_scales[i].to(torch.float32),
                                            False,
                                            False,
                                            fp8_dtype=w_dtype)
        w13 = w13_fp8
        w2 = w2_fp8

        ref_w13 = torch.empty_like(w13_fp8, dtype=dtype)
        ref_w2 = torch.empty_like(w2_fp8, dtype=dtype)
        for i in range(num_experts):
            ref_w13[i] = w13_fp8[i].to(dtype) * w13_scales[i]
            ref_w2[i] = w2_fp8[i].to(dtype) * w2_scales[i]
    else:
        w13_scales = None
        w2_scales = None
        ref_w13 = w13
        ref_w2 = w2

    ref_out = ref_fused_moe(
        ref_a,
        ref_w13,
        w13_bias,
        ref_w2,
        w2_bias,
        flat_expert_weights,
        flat_expert_indices,
        topk,
        activation,
        e,
    )


    fused_moe_impl = XpuFusedMoe(
                w13=w13,
                w13_scales=w13_scales,
                w13_bias=w13_bias,
                w2=w2,
                w2_scales=w2_scales,
                w2_bias=w2_bias,
                n_experts_per_token=topk,
                activation=activation,
                num_experts=e,
                activation_situ_beta=4.0 if activation == "situ" else None,
                activation_situ_linear_beta=(
                    25.0 if activation == "situ" else None),
            )
    fused_moe_impl.prepack_weights()

    def run(hidden_states, topk_weights, topk_ids, impl=fused_moe_impl):
        output = torch.empty_like(ref_out)
        impl.apply(
            output=output,
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        )
        return output

    # Under graph, routing is zeroed during capture (all tokens -> expert 0).
    moe_inputs = [a, expert_scores, expert_indices]
    output = (run_with_xpu_graph(run, moe_inputs)
              if use_graph else run(*moe_inputs))

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)
    del fused_moe_impl


@pytest.mark.parametrize("m,n,k", [(1, 256, 128), (16, 256, 128)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
def test_fused_moe_hooks(m, n, k, e, topk, dtype):
    """Hooks adding biases to the grouped GEMM outputs must match a
    reference that applies the same biases inside the experts."""
    seed_everything(7)

    a = torch.randn((m, n), device=DEVICE, dtype=dtype) / 16
    w13 = torch.randn((e, 2 * k, n), device=DEVICE, dtype=dtype) / 16
    w2 = torch.randn((e, n, k), device=DEVICE, dtype=dtype) / 16
    w13_bias = torch.randn((e, 2 * k), device=DEVICE, dtype=dtype) / 16
    w2_bias = torch.randn((e, n), device=DEVICE, dtype=dtype) / 16

    scores = torch.randn((m, e), device=DEVICE, dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    ref_out = ref_fused_moe(
        a.clone(),
        w13,
        w13_bias,
        w2,
        w2_bias,
        expert_scores.view(-1, 1),
        expert_indices.view(-1),
        topk,
        "silu",
        e,
    )

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=None,
        w13_bias=None,
        w2=w2,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    fused_moe_impl.prepack_weights()

    flat_experts = expert_indices.view(-1).long()
    calls = []

    def activation_hook(gemm1_output, row_map):
        calls.append(("act", tuple(gemm1_output.shape), tuple(row_map.shape)))
        gemm1_output[row_map.view(-1).long()] += w13_bias[flat_experts]

    def output_hook(gemm2_output, act_output, row_map):
        calls.append(("out", tuple(gemm2_output.shape), tuple(row_map.shape)))
        assert act_output.shape == (m * topk, k)
        gemm2_output[row_map.view(-1).long()] += w2_bias[flat_experts]

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
        activation_hook=activation_hook,
        output_hook=output_hook,
    )

    assert calls == [
        ("act", (m * topk, 2 * k), (m, topk)),
        ("out", (m * topk, n), (m, topk)),
    ]
    rtol, atol = (1e-2, 1e-2) if dtype == torch.float16 else (2e-2, 2e-2)
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)
    del fused_moe_impl


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_int4(m, n, k, e, topk, dtype, has_bias):
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 128

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    assert hidden_size % group_size == 0, \
        "hidden_size must be divisible by group_size"
    assert intermediate_size % group_size == 0, \
        "intermediate_size must be divisible by group_size"
    random_exponents = torch.randint(
        -5,
        -4, (num_experts, 2 * intermediate_size, group_num_13),
        device=DEVICE)
    w13_scales = torch.pow(2.0, random_exponents.float()).to(dtype)
    random_exponents = torch.randint(-5,
                                     -4,
                                     (num_experts, hidden_size, group_num_2),
                                     device=DEVICE)
    w2_scales = torch.pow(2.0, random_exponents.float()).to(dtype)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_uint4(w13[i], w13_scales[i], group_size)
        ref_2[i] = dequantize_uint4(w2[i], w2_scales[i], group_size)

    ref_out = ref_fused_moe(ref_a, ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e)
    
    fused_moe_impl = XpuFusedMoe(
                w13=w13,
                w13_scales=w13_scales,
                w13_bias=w13_bias,
                w2=w2,
                w2_scales=w2_scales,
                w2_bias=w2_bias,
                n_experts_per_token=topk,
                activation="silu",
                num_experts=e,
            )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 2e-2
        atol = 2e-2
    else:
        rtol = 2e-1
        atol = 2e-1
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m", [1, 7, 64])
@pytest.mark.parametrize("ep_rank", [0, 3])
def test_fused_moe_int4_ids_valid(m, ep_rank):
    """ids_valid with a caller-zeroed rows_per_expert gives the default
    path's output bit for bit once unrouted ids are mapped to an expert the
    rank does not own (the expert-parallel caller's sentinel)."""
    seed_everything(7)
    hidden_size, intermediate_size, e, ep_size, topk = 512, 256, 16, 4, 4
    group_size, dtype = 128, torch.bfloat16
    local = e // ep_size

    def make_w(*shape):
        return torch.randint(0, 0xff, shape, device=DEVICE).to(torch.uint8)

    def make_s(*shape):
        return torch.pow(
            2.0,
            torch.randint(-5, -4, shape, device=DEVICE).float()).to(dtype)

    w13 = make_w(local, 2 * intermediate_size, hidden_size // 2)
    w2 = make_w(local, hidden_size, intermediate_size // 2)
    w13_s = make_s(local, 2 * intermediate_size, hidden_size // group_size)
    w2_s = make_s(local, hidden_size, intermediate_size // group_size)
    expert_map = torch.full((e, ), -1, dtype=torch.int32, device=DEVICE)
    expert_map[ep_rank * local:(ep_rank + 1) * local] = torch.arange(
        local, dtype=torch.int32, device=DEVICE)
    impl = XpuFusedMoe(w13=w13, w13_scales=w13_s, w13_bias=None, w2=w2,
                       w2_scales=w2_s, w2_bias=None, n_experts_per_token=topk,
                       activation="silu", num_experts=local, ep_rank=ep_rank,
                       ep_size=ep_size, expert_map=expert_map)
    impl.prepack_weights()

    a = torch.randn((m, hidden_size), device=DEVICE, dtype=dtype) / 16
    weights, ids = torch.topk(
        torch.randn((m, e), device=DEVICE, dtype=torch.float32), k=topk,
        dim=-1)
    ids = ids.to(torch.int32)
    ids[::3, 1] = -1  # unrouted slots
    raw_ids = ids.clone()
    sentinel = e - 1 if ep_rank == 0 else 0
    ids = torch.where(ids < 0, sentinel, ids)

    ref = torch.empty_like(a)
    impl.apply(output=ref, hidden_states=a, topk_weights=weights,
               topk_ids=ids)
    out = torch.empty_like(a)
    rpe = torch.zeros((local, ), dtype=torch.int32, device=DEVICE)
    impl.apply(output=out, hidden_states=a, topk_weights=weights,
               topk_ids=ids, ids_valid=True, rows_per_expert=rpe)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert int(rpe.sum()) == int((expert_map[ids.long()] >= 0).sum())

    # A reused buffer holding stale counts: the op clears it itself.
    rpe.fill_(7)
    out2 = torch.empty_like(a)
    impl.apply(output=out2, hidden_states=a, topk_weights=weights,
               topk_ids=ids, ids_valid=True, rows_per_expert=rpe)
    torch.testing.assert_close(out2, ref, rtol=0, atol=0)
    assert int(rpe.sum()) == int((expert_map[ids.long()] >= 0).sum())

    # Raw ids (no sentinel rewrite) and a caller buffer holding garbage, as
    # a caller keyed on the capability markers passes them.
    assert XpuFusedMoe.HANDLES_UNOWNED_IDS
    assert XpuFusedMoe.CLEARS_ROWS_PER_EXPERT
    rpe.fill_(-3)
    out4 = torch.empty_like(a)
    impl.apply(output=out4, hidden_states=a, topk_weights=weights,
               topk_ids=raw_ids, rows_per_expert=rpe)
    torch.testing.assert_close(out4, ref, rtol=0, atol=0)

    # A malformed expert map entry (below -1) is skipped like -1.
    bad_map = expert_map.clone()
    bad_map[expert_map < 0] = -5
    out5 = torch.empty_like(a)
    impl.apply(output=out5, hidden_states=a, topk_weights=weights,
               topk_ids=raw_ids, expert_map=bad_map)
    torch.testing.assert_close(out5, ref, rtol=0, atol=0)

    # Ids outside [0, e) are skipped like a non-local expert, never used to
    # index the expert map.
    ids_oob = ids.clone()
    ids_oob[::3, 1] = e + 5
    out3 = torch.empty_like(a)
    impl.apply(output=out3, hidden_states=a, topk_weights=weights,
               topk_ids=ids_oob, ids_valid=True)
    torch.testing.assert_close(out3, ref, rtol=0, atol=0)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_fused_moe_mxfp4(m, n, k, e, topk, dtype, has_bias, activation):
    seed_everything(7)

    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 32

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    w13_scales = torch.randint(
        0,
        0x6f, (num_experts, 2 * intermediate_size, group_num_13),
        dtype=torch.uint8,
        device=DEVICE)
    w2_scales = torch.randint(0,
                              0x6f, (num_experts, hidden_size, group_num_2),
                              dtype=torch.uint8,
                              device=DEVICE)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_mxfp4(w13[i], w13_scales[i], group_size, dtype)
        ref_2[i] = dequantize_mxfp4(w2[i], w2_scales[i], group_size, dtype)

    ref_out = ref_fused_moe(
        ref_a,
        ref_13,
        w13_bias,
        ref_2,
        w2_bias,
        flat_expert_weights,
        flat_expert_indices,
        topk,
        activation,
        e,
    )

    fused_moe_impl = XpuFusedMoe(
                w13=w13.view(torch.float4_e2m1fn_x2),
                w13_scales=w13_scales,
                w13_bias=w13_bias,
                w2=w2.view(torch.float4_e2m1fn_x2),
                w2_scales=w2_scales,
                w2_bias=w2_bias,
                n_experts_per_token=topk,
                activation=activation,
                num_experts=e,
                activation_situ_beta=4.0 if activation == "situ" else None,
                activation_situ_linear_beta=(
                    25.0 if activation == "situ" else None),
            )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)



@pytest.mark.parametrize("m,n,k", [(1, 256, 128), (4, 256, 128)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_mxfp8(m, n, k, e, topk, dtype, has_bias):
    """Native MXFP8 fused MoE vs dequant-weight reference."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 32
    assert hidden_size % group_size == 0
    assert intermediate_size % group_size == 0

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    from tests.ops.mx_utils import to_mxfp

    # XpuFusedMoe takes weights in the vLLM checkpoint layout [E, N, K] with
    # [E, N, K // group] scales and relayouts them for the target kernel.
    w13 = torch.empty(num_experts,
                      2 * intermediate_size,
                      hidden_size,
                      dtype=torch.float8_e4m3fn,
                      device=DEVICE)
    w2 = torch.empty(num_experts,
                     hidden_size,
                     intermediate_size,
                     dtype=torch.float8_e4m3fn,
                     device=DEVICE)
    w13_scales = torch.empty(num_experts,
                             2 * intermediate_size,
                             hidden_size // group_size,
                             dtype=torch.uint8,
                             device=DEVICE)
    w2_scales = torch.empty(num_experts,
                            hidden_size,
                            intermediate_size // group_size,
                            dtype=torch.uint8,
                            device=DEVICE)
    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        w13_hp = torch.randn(2 * intermediate_size,
                             hidden_size,
                             dtype=torch.float32) / 16
        w2_hp = torch.randn(hidden_size,
                            intermediate_size,
                            dtype=torch.float32) / 16
        # to_mxfp blocks the last dim, which is K in the checkpoint layout.
        sc13, lp13 = to_mxfp(w13_hp, format="mxfp8")
        sc2, lp2 = to_mxfp(w2_hp, format="mxfp8")
        w13[i] = lp13.to(DEVICE)
        w2[i] = lp2.to(DEVICE)
        w13_scales[i] = sc13.view(torch.uint8).to(DEVICE)
        w2_scales[i] = sc2.view(torch.uint8).to(DEVICE)
        # Dequant gold (same as moe_utils.dequant_mxfp8_wei)
        ref_13[i] = (lp13.to(torch.float32) * sc13.view(
            torch.float8_e8m0fnu).to(torch.float32).repeat_interleave(
                group_size, dim=-1)).to(dtype).to(DEVICE)
        ref_2[i] = (lp2.to(torch.float32) * sc2.view(
            torch.float8_e8m0fnu).to(torch.float32).repeat_interleave(
                group_size, dim=-1)).to(dtype).to(DEVICE)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None

    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)
    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    # Local ref_fused_moe expects [E, N, K] and uses A @ W.T.
    ref_out = ref_fused_moe(a.clone(), ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e)

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=w13_bias,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=w2_bias,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    fused_moe_impl.prepack_weights()
    assert fused_moe_impl.is_mxfp8
    assert fused_moe_impl._use_ref is False

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    # Native path is W8A16 (bf16/fp16 A, MXFP8 B); gold is dequant-weight bf16.
    # Act-side qdq from moe_utils.ref_fused_moe is intentionally not applied.
    torch.testing.assert_close(output, ref_out, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("m,n,k", [(4, 256, 256)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_fp8block(m, n, k, e, topk, dtype, has_bias):
    """Native block-FP8 fused MoE (in-kernel scales) vs dequant-weight ref."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    from vllm_xpu_kernels.moe_utils import dequant_fp8_block_wei

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    assert hidden_size % 128 == 0
    assert intermediate_size % 128 == 0

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    # Checkpoint layout [E, N, K] with [E, N/128, K/128] block scales.
    w13 = torch.empty(num_experts,
                      2 * intermediate_size,
                      hidden_size,
                      dtype=torch.float8_e4m3fn,
                      device=DEVICE)
    w2 = torch.empty(num_experts,
                     hidden_size,
                     intermediate_size,
                     dtype=torch.float8_e4m3fn,
                     device=DEVICE)
    w13_scales = (torch.randn(num_experts,
                              (2 * intermediate_size) // 128,
                              hidden_size // 128,
                              device=DEVICE,
                              dtype=torch.float32).abs() + 0.01)
    w2_scales = (torch.randn(num_experts,
                             hidden_size // 128,
                             intermediate_size // 128,
                             device=DEVICE,
                             dtype=torch.float32).abs() + 0.01)
    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        w13_hp = torch.randn(2 * intermediate_size,
                             hidden_size,
                             device=DEVICE,
                             dtype=torch.float32) / 16
        w2_hp = torch.randn(hidden_size,
                            intermediate_size,
                            device=DEVICE,
                            dtype=torch.float32) / 16
        w13[i] = w13_hp.to(torch.float8_e4m3fn)
        w2[i] = w2_hp.to(torch.float8_e4m3fn)
        ref_13[i] = dequant_fp8_block_wei(w13[i], w13_scales[i]).to(dtype)
        ref_2[i] = dequant_fp8_block_wei(w2[i], w2_scales[i]).to(dtype)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None

    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)
    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_out = ref_fused_moe(a.clone(), ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e)

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=w13_bias,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=w2_bias,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    fused_moe_impl.prepack_weights()
    assert fused_moe_impl.is_block_fp8
    assert fused_moe_impl.gemm1_wei_scales is not None
    assert fused_moe_impl.w13.dtype == torch.float8_e4m3fn
    assert fused_moe_impl._use_ref is False

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )
    torch.testing.assert_close(output, ref_out, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("num_tokens", [1, 4, 16])
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_fused_moe_mxfp4_topk16(num_tokens, activation):
    test_fused_moe_mxfp4(
        num_tokens,
        256,
        256,
        32,
        16,
        torch.bfloat16,
        False,
        activation,
    )


FUSED_MOE_MNK_FACTORS = [
    (1, 1024, 1024),
    (4, 1024, 1024),
    (16, 1024, 1024),
    (8192, 1024, 1024),
]


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.float16], ids=format_tc)
@pytest.mark.parametrize("w_dtype", [torch.float8_e5m2, None], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_ep(m, n, k, e, topk, ep_rank, ep_size, dtype, w_dtype,
                      has_bias):
    seed_everything(7)

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = torch.randn((num_experts, 2 * intermediate_size, hidden_size),
                      device=DEVICE,
                      dtype=dtype) / 16
    w2 = torch.randn((num_experts, hidden_size, intermediate_size),
                     device=DEVICE,
                     dtype=dtype) / 16
    ref_a = a.clone()

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    if w_dtype is not None:
        w13_fp8 = torch.empty_like(w13, dtype=w_dtype)
        w2_fp8 = torch.empty_like(w2, dtype=w_dtype)

        # scale
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w13_scales = torch.pow(2.0, random_exponents.float())
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w2_scales = torch.pow(2.0, random_exponents.float())

        for i in range(num_experts):
            w13_fp8[i], _ = scaled_fp8_quant(w13[i],
                                             w13_scales[i].to(torch.float32),
                                             False,
                                             False,
                                             fp8_dtype=w_dtype)
            w2_fp8[i], _ = scaled_fp8_quant(w2[i],
                                            w2_scales[i].to(torch.float32),
                                            False,
                                            False,
                                            fp8_dtype=w_dtype)
        w13 = w13_fp8
        w2 = w2_fp8

        ref_w13 = torch.empty_like(w13_fp8, dtype=dtype)
        ref_w2 = torch.empty_like(w2_fp8, dtype=dtype)
        for i in range(num_experts):
            ref_w13[i] = w13_fp8[i].to(dtype) * w13_scales[i]
            ref_w2[i] = w2_fp8[i].to(dtype) * w2_scales[i]
    else:
        w13_scales = None
        w2_scales = None
        ref_w13 = w13
        ref_w2 = w2

    e //= ep_size

    ref_out = ref_fused_moe(ref_a, ref_w13, w13_bias, ref_w2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e, ep_rank, ep_size)

    expert_start_id = e * ep_rank
    expert_end_id = expert_start_id + e


    fused_moe_impl = XpuFusedMoe(
                w13=w13[expert_start_id:expert_end_id],
                w13_scales=w13_scales[expert_start_id:expert_end_id]
                if w13_scales is not None else None,
                w13_bias=w13_bias[expert_start_id:expert_end_id]
                if w13_bias is not None else None,
                w2=w2[expert_start_id:expert_end_id],
                w2_scales=w2_scales[expert_start_id:expert_end_id]
                if w2_scales is not None else None,
                w2_bias=w2_bias[expert_start_id:expert_end_id]
                if w2_bias is not None else None,
                n_experts_per_token=topk,
                activation="silu",
                num_experts=e,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", [(16, 1024, 1024)])
@pytest.mark.parametrize("ep_rank", [0, 3])
def test_fused_moe_explicit_expert_map_without_ep(m, n, k, ep_rank):
    """An expert_map given to the constructor is used at ep_size=1 too: the
    experts it maps to -1 are skipped, as with the same slice under EP."""
    seed_everything(7)
    dtype, e, topk, ep_size = torch.float16, 16, 2, 4
    a = torch.randn((m, n), device=DEVICE, dtype=dtype) / 16
    w13 = torch.randn((e, 2 * k, n), device=DEVICE, dtype=dtype) / 16
    w2 = torch.randn((e, n, k), device=DEVICE, dtype=dtype) / 16
    scores = torch.randn((m, e), device=DEVICE, dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores, k=topk, dim=-1)

    local = e // ep_size
    ref_out = ref_fused_moe(a.clone(), w13, None, w2, None,
                            expert_scores.view(-1, 1), expert_indices.view(-1),
                            topk, "silu", local, ep_rank, ep_size)

    start = local * ep_rank
    expert_map = torch.full((e, ), -1, dtype=torch.int32, device=DEVICE)
    expert_map[start:start + local] = torch.arange(local,
                                                   dtype=torch.int32,
                                                   device=DEVICE)
    fused_moe_impl = XpuFusedMoe(
        w13=w13[start:start + local],
        w13_scales=None,
        w13_bias=None,
        w2=w2[start:start + local],
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=local,
        ep_rank=0,
        ep_size=1,
        expert_map=expert_map,
    )
    fused_moe_impl.prepack_weights()
    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )
    torch.testing.assert_close(output, ref_out, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_int4_ep(m, n, k, e, topk, ep_rank, ep_size, dtype,
                           has_bias):
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 128

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    assert hidden_size % group_size == 0, \
        "hidden_size must be divisible by group_size"
    assert intermediate_size % group_size == 0, \
        "intermediate_size must be divisible by group_size"
    random_exponents = torch.randint(
        -5,
        -4, (num_experts, 2 * intermediate_size, group_num_13),
        device=DEVICE)
    w13_scales = torch.pow(2.0, random_exponents.float()).to(dtype)
    random_exponents = torch.randint(-5,
                                     -4,
                                     (num_experts, hidden_size, group_num_2),
                                     device=DEVICE)
    w2_scales = torch.pow(2.0, random_exponents.float()).to(dtype)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_uint4(w13[i], w13_scales[i], group_size)
        ref_2[i] = dequantize_uint4(w2[i], w2_scales[i], group_size)

    e //= ep_size

    ref_out = ref_fused_moe(ref_a, ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e, ep_rank, ep_size)

    expert_start_id = e * ep_rank
    expert_end_id = expert_start_id + e

    fused_moe_impl = XpuFusedMoe(
                w13=w13[expert_start_id:expert_end_id],
                w13_scales=w13_scales[expert_start_id:expert_end_id]
                if w13_scales is not None else None,
                w13_bias=w13_bias[expert_start_id:expert_end_id]
                if w13_bias is not None else None,
                w2=w2[expert_start_id:expert_end_id],
                w2_scales=w2_scales[expert_start_id:expert_end_id]
                if w2_scales is not None else None,
                w2_bias=w2_bias[expert_start_id:expert_end_id]
                if w2_bias is not None else None,
                n_experts_per_token=topk,
                activation="silu",
                num_experts=e,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 2e-2
        atol = 2e-2
    else:
        rtol = 2e-1
        atol = 2e-1
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.float16], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_mxfp4_ep(m, n, k, e, topk, ep_rank, ep_size, dtype,
                            has_bias):
    seed_everything(7)

    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 32

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    w13_scales = torch.randint(
        0,
        0x6f, (num_experts, 2 * intermediate_size, group_num_13),
        dtype=torch.uint8,
        device=DEVICE)
    w2_scales = torch.randint(0,
                              0x6f, (num_experts, hidden_size, group_num_2),
                              dtype=torch.uint8,
                              device=DEVICE)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_mxfp4(w13[i], w13_scales[i], group_size, dtype)
        ref_2[i] = dequantize_mxfp4(w2[i], w2_scales[i], group_size, dtype)

    e //= ep_size

    ref_out = ref_fused_moe(ref_a, ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e, ep_rank, ep_size)

    expert_start_id = e * ep_rank
    expert_end_id = expert_start_id + e

    fused_moe_impl = XpuFusedMoe(
                w13=w13[expert_start_id:expert_end_id].view(torch.float4_e2m1fn_x2),
                w13_scales=w13_scales[expert_start_id:expert_end_id]
                if w13_scales is not None else None,
                w13_bias=w13_bias[expert_start_id:expert_end_id]
                if w13_bias is not None else None,
                w2=w2[expert_start_id:expert_end_id].view(torch.float4_e2m1fn_x2),
                w2_scales=w2_scales[expert_start_id:expert_end_id]
                if w2_scales is not None else None,
                w2_bias=w2_bias[expert_start_id:expert_end_id]
                if w2_bias is not None else None,
                n_experts_per_token=topk,
                activation="silu",
                num_experts=e,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS) 
@pytest.mark.parametrize("e", [16])
@pytest.mark.parametrize("topk", [1])
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("gemm1_clamp_limit", [5.0, 10.0])
def test_fused_moe_clamp_limit(m, n, k, e, topk, dtype, gemm1_clamp_limit):
    """Test that gemm1_clamp_limit correctly clamps gate/up after GEMM1."""
    seed_everything(7)

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e

    # Use /2 scaling so GEMM1 std ≈ 0.25 * sqrt(k) ≈ 8 for k=1024,
    # ensuring values exceed clamp_limit=5.0 (~53%) and 10.0 (~21%).
    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 2
    w13 = torch.randn((num_experts, 2 * intermediate_size, hidden_size),
                      device=DEVICE,
                      dtype=dtype) / 2
    w2 = torch.randn((num_experts, hidden_size, intermediate_size),
                     device=DEVICE,
                     dtype=dtype) / 16
    ref_a = a.clone()

    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_out = ref_fused_moe(ref_a, w13.clone(), None, w2.clone(), None,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e,
                            gemm1_clamp_limit=gemm1_clamp_limit)


    fused_moe_impl = XpuFusedMoe(
                w13=w13,
                w13_scales=None,
                w13_bias=None,
                w2=w2,
                w2_scales=None,
                w2_bias=None,
                n_experts_per_token=topk,
                activation="silu",
                num_experts=e,
                gemm1_clamp_limit=gemm1_clamp_limit,
            )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    # Use relative tolerance proportional to output magnitude since bf16
    # accumulation error scales with intermediate values after clamp.
    output_scale = ref_out.abs().max().item()
    rtol = 2e-2
    atol = max(output_scale * 0.02, 0.5)
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)

    # Verify clamp actually took effect: without clamp the result should differ.
    ref_out_no_clamp = ref_fused_moe(ref_a, w13.transpose(-1, -2).clone(),
                                     None,
                                     w2.transpose(-1, -2).clone(), None,
                                     flat_expert_weights,
                                     flat_expert_indices, topk, "silu", e,
                                     gemm1_clamp_limit=None)
    assert not torch.allclose(output, ref_out_no_clamp, rtol=rtol,
                              atol=atol), \
        f"clamp_limit={gemm1_clamp_limit} should produce different results"


def test_fused_moe_int4_padding_rows_need_no_mask():
    """Rows whose ids are all negative (DP padding) hold NaN activations: the
    kernel path never computes them, every other row equals the result
    without the padding rows, and the padding rows come out as zeros."""
    seed_everything(7)
    hidden_size, intermediate_size, e, topk = 512, 256, 16, 4
    group_size, dtype = 128, torch.bfloat16

    def make_w(*shape):
        return torch.randint(0, 0xff, shape, device=DEVICE).to(torch.uint8)

    def make_s(*shape):
        return torch.pow(
            2.0,
            torch.randint(-5, -4, shape, device=DEVICE).float()).to(dtype)

    impl = XpuFusedMoe(
        w13=make_w(e, 2 * intermediate_size, hidden_size // 2),
        w13_scales=make_s(e, 2 * intermediate_size, hidden_size // group_size),
        w13_bias=None, w2=make_w(e, hidden_size, intermediate_size // 2),
        w2_scales=make_s(e, hidden_size, intermediate_size // group_size),
        w2_bias=None, n_experts_per_token=topk, activation="silu",
        num_experts=e)
    impl.prepack_weights()
    m, pad = 24, 5
    a = torch.randn((m, hidden_size), device=DEVICE, dtype=dtype) / 16
    weights, ids = torch.topk(
        torch.randn((m, e), device=DEVICE, dtype=torch.float32), k=topk,
        dim=-1)
    ids = ids.to(torch.int32)
    ref = torch.empty_like(a)
    impl.apply(output=ref, hidden_states=a, topk_weights=weights,
               topk_ids=ids)
    a_pad = torch.cat([a, torch.full((pad, hidden_size), float("nan"),
                                     device=DEVICE, dtype=dtype)])
    ids_pad = torch.cat([ids, torch.full((pad, topk), -1, device=DEVICE,
                                         dtype=torch.int32)])
    w_pad = torch.cat([weights, torch.ones((pad, topk), device=DEVICE)])
    for ids_valid in (False, True):
        out = torch.empty_like(a_pad)
        impl.apply(output=out, hidden_states=a_pad, topk_weights=w_pad,
                   topk_ids=ids_pad, ids_valid=ids_valid)
        torch.testing.assert_close(out[:m], ref, rtol=0, atol=0)
        assert not out[m:].any()


@pytest.mark.parametrize("ep_rank", [None, 0, 3])
def test_fused_moe_int4_w4a8_padding_rows_and_counts(ep_rank):
    """W4A8: NaN padding rows (all ids negative) come out as zeros with no
    mask, every other row equals the result without the padding rows, and a
    caller's stale rows_per_expert is filled with the remap's counts."""
    seed_everything(7)
    hidden_size, intermediate_size, e, topk = 512, 256, 16, 4
    group_size, dtype = 128, torch.bfloat16
    ep_size = 1 if ep_rank is None else 4
    local = e // ep_size

    def make_w(*shape):
        return torch.randint(0, 0xff, shape, device=DEVICE).to(torch.uint8)

    def make_s(*shape):
        return torch.pow(
            2.0,
            torch.randint(-5, -4, shape, device=DEVICE).float()).to(dtype)

    expert_map = None
    if ep_rank is not None:
        expert_map = torch.full((e, ), -1, dtype=torch.int32, device=DEVICE)
        expert_map[ep_rank * local:(ep_rank + 1) * local] = torch.arange(
            local, dtype=torch.int32, device=DEVICE)
    impl = XpuFusedMoe(
        w13=make_w(local, 2 * intermediate_size, hidden_size // 2),
        w13_scales=make_s(local, 2 * intermediate_size,
                          hidden_size // group_size),
        w13_bias=None, w2=make_w(local, hidden_size, intermediate_size // 2),
        w2_scales=make_s(local, hidden_size, intermediate_size // group_size),
        w2_bias=None, n_experts_per_token=topk, activation="silu",
        num_experts=local, ep_rank=ep_rank or 0, ep_size=ep_size,
        expert_map=expert_map)
    impl.prepack_weights()
    m, pad = 24, 5
    a = torch.randn((m, hidden_size), device=DEVICE, dtype=dtype) / 16
    weights, ids = torch.topk(
        torch.randn((m, e), device=DEVICE, dtype=torch.float32), k=topk,
        dim=-1)
    ids = ids.to(torch.int32)
    ids[::3, 1] = -1
    ref = torch.empty_like(a)
    impl.apply(output=ref, hidden_states=a, topk_weights=weights,
               topk_ids=ids, w4a8=True)
    assert impl._w4a8_why is None
    a_pad = torch.cat([a, torch.full((pad, hidden_size), float("nan"),
                                     device=DEVICE, dtype=dtype)])
    ids_pad = torch.cat([ids, torch.full((pad, topk), -1, device=DEVICE,
                                         dtype=torch.int32)])
    w_pad = torch.cat([weights, torch.ones((pad, topk), device=DEVICE)])
    em = expert_map if expert_map is not None else torch.arange(
        e, dtype=torch.int32, device=DEVICE)
    loc = em[ids_pad[ids_pad >= 0].long()].long()
    expected = torch.bincount(loc[loc >= 0], minlength=local)
    for ids_valid in (False, True):
        rpe = torch.full((local, ), 7, dtype=torch.int32, device=DEVICE)
        out = torch.empty_like(a_pad)
        impl.apply(output=out, hidden_states=a_pad, topk_weights=w_pad,
                   topk_ids=ids_pad, w4a8=True, ids_valid=ids_valid,
                   rows_per_expert=rpe)
        torch.testing.assert_close(out[:m], ref, rtol=0, atol=0)
        assert not out[m:].any()
        assert torch.equal(rpe.long(), expected)


@pytest.mark.parametrize("ep_rank", [None, 0, 3])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 33])
@pytest.mark.parametrize("pad_ids", ["negative", "owned"])
def test_fused_moe_int4_w4a8_fused_decode_bits(ep_rank, m, pad_ids,
                                               monkeypatch):
    """The fused W4A8 decode path (VLLM_XPU_W4A8_FUSED_MOE=1: silu + quant
    in one kernel; =2: stock silu_and_mul and quant) gives the unfused
    path's output and rows_per_expert bit for bit on the device: QFN's
    expert shapes (H 2560, I 640, g128, top-10), unrouted slots, NaN padding
    rows with negative ids or with an id this rank owns (computed as a real
    expert on both paths), expert parallelism off and on (a moved
    placement). This is the device half of tests/fused_moe/
    test_moe_w4a8_fused_cpu.py, which proves the composition on CPU."""
    from vllm_xpu_kernels import moe_w4a8
    if moe_w4a8.load_fused_ops() is None:
        pytest.skip("this build has no fused W4A8 decode ops")
    seed_everything(11)
    hidden_size, intermediate_size, e, topk = 2560, 640, 64, 10
    group_size, dtype = 128, torch.bfloat16
    ep_size = 1 if ep_rank is None else 4
    local = e // ep_size

    def make_w(*shape):
        return torch.randint(0, 0xff, shape, device=DEVICE).to(torch.uint8)

    def make_s(*shape):
        return (torch.rand(shape, device=DEVICE) / 256 + 1e-4).to(dtype)

    expert_map = None
    if ep_rank is not None:
        g = torch.Generator().manual_seed(ep_rank)
        perm = torch.randperm(e, generator=g)
        expert_map = torch.full((e, ), -1, dtype=torch.int32)
        expert_map[perm[:local]] = torch.arange(local, dtype=torch.int32)
        expert_map = expert_map.to(DEVICE)
    impl = XpuFusedMoe(
        w13=make_w(local, 2 * intermediate_size, hidden_size // 2),
        w13_scales=make_s(local, 2 * intermediate_size,
                          hidden_size // group_size),
        w13_bias=None, w2=make_w(local, hidden_size, intermediate_size // 2),
        w2_scales=make_s(local, hidden_size, intermediate_size // group_size),
        w2_bias=None, n_experts_per_token=topk, activation="silu",
        num_experts=local, ep_rank=ep_rank or 0, ep_size=ep_size,
        expert_map=expert_map)
    impl.prepack_weights()
    pad = 3
    a = torch.randn((m + pad, hidden_size), device=DEVICE, dtype=dtype) / 4
    a[:, :16] *= 20  # outlier channels, as in the HC streams
    a[m:] = float("nan")
    weights, ids = torch.topk(
        torch.randn((m + pad, e), device=DEVICE,
                    dtype=torch.float32).softmax(-1), k=topk, dim=-1)
    ids = ids.to(torch.int32)
    ids[::3, 1] = -1
    if pad_ids == "negative":
        ids[m:] = -1
    else:
        em = expert_map if expert_map is not None else torch.arange(
            e, dtype=torch.int32, device=DEVICE)
        ids[m:] = int((em >= 0).nonzero()[0])  # an expert this rank owns

    results = {}
    for mode in (0, 1, 2):
        monkeypatch.setattr(moe_w4a8, "_FUSED", mode)
        rpe = torch.full((local, ), 7, dtype=torch.int32, device=DEVICE)
        out = torch.full_like(a, 3.0)
        impl.apply(output=out, hidden_states=a, topk_weights=weights,
                   topk_ids=ids, w4a8=True, ids_valid=True,
                   rows_per_expert=rpe)
        torch.xpu.synchronize()
        results[mode] = (out.view(torch.int16).cpu(), rpe.cpu())
    assert impl._w4a8_why is None
    for mode in (1, 2):
        assert torch.equal(results[mode][0], results[0][0]), mode
        assert torch.equal(results[mode][1], results[0][1]), mode
    if pad_ids == "negative":
        assert not results[1][0][m:].any()


@pytest.mark.parametrize("rows", [8, 81, 300])
def test_w4a8_tile_override_bits(rows):
    """Every plain W4A8 tile the override can name gives the auto tile's
    bits (same k order and epilogue per element) and is the one dispatched."""
    seed_everything(3)
    e, n, k = 4, 1280, 2560
    a = torch.randint(-127, 128, (rows * e, k), dtype=torch.int8,
                      device=DEVICE)
    a_s = (torch.rand((rows * e, 1), device=DEVICE) / 64 + 1e-3)
    w = torch.randint(-128, 128, (e, n, k // 2), dtype=torch.int8,
                      device=DEVICE)
    ws = (torch.rand((e, n, k // 128), device=DEVICE) / 256 + 1e-4).to(
        torch.bfloat16)
    rpe = torch.full((e, ), rows, dtype=torch.int32, device=DEVICE)
    op = torch.ops._xpu_C.cutlass_grouped_gemm_w4a8
    ref = torch.empty((rows * e, n), dtype=torch.bfloat16, device=DEVICE)
    op(a, a_s, w, ws, None, ref, rpe, n, k, e)
    for tile in ("8x64", "16x64", "32x64", "8x128s8", "16x128s8",
                 "32x128s8", "8x128s4", "16x128s4", "32x128s4", "128x256"):
        d = torch.empty_like(ref)
        op(a, a_s, w, ws, None, d, rpe, n, k, e, tile)
        torch.xpu.synchronize()
        assert torch.ops._xpu_C._cutlass_grouped_gemm_last_w4a8_tile() == tile
        assert torch.equal(d.view(torch.int16), ref.view(torch.int16)), tile
