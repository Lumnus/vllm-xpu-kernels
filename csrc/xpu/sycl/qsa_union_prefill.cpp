// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch entry of the Qwen4Exp QSA union prefill (qsa_union_prefill.hpp).

#include <sycl/sycl.hpp>

#include <ATen/ATen.h>
#include <c10/util/Float8_e4m3fn.h>
#include <torch/all.h>

#include "utils.h"
#include "xpu/sycl/qsa_union_prefill.hpp"

namespace {

using namespace vllm::qsa_union;

int64_t tiles_of(int64_t rows, int64_t r) { return (rows + r - 1) / r; }

}  // namespace

// int32 elements of the workspace of a call: per tile CAP block ids, CAP
// masks and one count.
static int64_t qsa_union_workspace_numel(int64_t num_rows, int64_t tile_rows) {
  TORCH_CHECK(tile_rows == 4 || tile_rows == 8, "tile_rows must be 4 or 8");
  const int64_t cap = tile_rows == 4 ? cap_of<4>() : cap_of<8>();
  return tiles_of(num_rows, tile_rows) * (2 * cap + 1);
}

void qsa_union_prefill(
    torch::Tensor& out,                  // [rows, Hq, 256] bf16
    const torch::Tensor& q,              // [rows, Hq, 256] bf16
    const torch::Tensor& k_cache,        // [pages, page, Hkv, 256] view
    const torch::Tensor& v_cache,        // [pages, page, Hkv, 256] view
    const torch::Tensor& indices,        // [rows, W + 1] int32
    const torch::Tensor& block_table,    // [reqs, PT] int32
    const torch::Tensor& token_to_req,   // [rows] int32
    const torch::Tensor& gate,           // [rows, Hq, 256] bf16 view
    torch::Tensor& workspace,            // int32, >= workspace_numel
    double softmax_scale,
    double output_scale,
    int64_t tile_rows,
    const std::optional<torch::Tensor>& k_scale,  // int8 per-token-head
    const std::optional<torch::Tensor>& v_scale) {
  const int64_t rows = q.size(0);
  if (rows == 0) return;
  TORCH_CHECK(tile_rows == 4 || tile_rows == 8, "tile_rows must be 4 or 8");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.stride(2) == 1, "q: bf16, dim contiguous");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.stride(2) == 1, "out: bf16, dim contiguous");
  TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && gate.stride(2) == 1, "gate: bf16, dim contiguous");
  TORCH_CHECK(q.size(2) == HD && k_cache.size(3) == HD && v_cache.size(3) == HD, "head_dim 256 only");
  TORCH_CHECK(k_cache.stride(3) == 1 && v_cache.stride(3) == 1, "K/V: dim contiguous");
  TORCH_CHECK(indices.scalar_type() == at::kInt && indices.stride(1) == 1, "indices: int32 rows");
  TORCH_CHECK(block_table.scalar_type() == at::kInt && block_table.stride(1) == 1, "block_table: int32");
  TORCH_CHECK(token_to_req.scalar_type() == at::kInt && token_to_req.is_contiguous(), "token_to_req: int32");
  TORCH_CHECK(workspace.scalar_type() == at::kInt && workspace.is_contiguous(), "workspace: int32");
  TORCH_CHECK(
      workspace.numel() >= qsa_union_workspace_numel(rows, tile_rows),
      "workspace too small");
  const int page = (int)k_cache.size(1);
  TORCH_CHECK(page % 4 == 0, "page size must be a multiple of the 4-token block");
  const int num_kv_heads = (int)k_cache.size(2);
  const int hq = (int)q.size(1);
  TORCH_CHECK(hq % num_kv_heads == 0, "GQA");
  const int G = hq / num_kv_heads;

  int kvt;
  const auto dt = k_cache.scalar_type();
  TORCH_CHECK(dt == v_cache.scalar_type(), "K/V dtype");
  if (dt == at::kBFloat16) {
    kvt = KV_BF16;
  } else if (dt == at::kFloat8_e4m3fn || dt == at::kByte) {
    kvt = KV_FP8;  // an fp8 cache is uint8 storage holding e4m3
  } else if (dt == at::kChar) {
    kvt = KV_I8PTH;
    TORCH_CHECK(k_scale.has_value() && v_scale.has_value(), "int8 KV needs per-token-head scales");
    TORCH_CHECK(k_scale->scalar_type() == at::kFloat && v_scale->scalar_type() == at::kFloat, "scales fp32");
  } else {
    TORCH_CHECK(false, "unsupported KV cache dtype ", dt);
  }

  const int W = (int)indices.size(1) - 1;
  const int64_t tiles = tiles_of(rows, tile_rows);
  const int cap = tile_rows == 4 ? cap_of<4>() : cap_of<8>();
  int32_t* ws = workspace.data_ptr<int32_t>();
  int32_t* u_blk = ws;
  uint32_t* u_mask = reinterpret_cast<uint32_t*>(ws + tiles * cap);
  int32_t* u_cnt = ws + 2 * tiles * cap;

  auto& queue = vllm::xpu::vllmGetQueue();

  // 1. union build
  {
    constexpr int WGS = 256;
#define QSA_UNION_BUILD(RV)                                                  \
  queue.submit([&](sycl::handler& cgh) {                                     \
    using K = UnionBuild<RV>;                                                \
    sycl::local_accessor<int32_t, 1> keys(sycl::range<1>(K::HS), cgh);      \
    sycl::local_accessor<uint32_t, 1> masks(sycl::range<1>(K::HS), cgh);     \
    sycl::local_accessor<int32_t, 1> misc(sycl::range<1>(2), cgh);           \
    K k{indices.data_ptr<int32_t>(),                                         \
        indices.stride(0),                                                   \
        W,                                                                   \
        block_table.data_ptr<int32_t>(),                                     \
        block_table.stride(0),                                               \
        (int)block_table.size(1),                                            \
        token_to_req.data_ptr<int32_t>(),                                    \
        (int)rows,                                                           \
        (int)block_table.size(0),                                            \
        page,                                                                \
        (int)k_cache.size(0),                                                \
        u_blk,                                                               \
        u_mask,                                                              \
        u_cnt,                                                               \
        keys,                                                                \
        masks,                                                               \
        misc};                                                               \
    cgh.parallel_for(sycl::nd_range<1>(tiles * WGS, WGS), k);                \
  })
    if (tile_rows == 4)
      QSA_UNION_BUILD(4);
    else
      QSA_UNION_BUILD(8);
#undef QSA_UNION_BUILD
  }

  // 2. attention over the union
  AttnArgs a{};
  a.q = reinterpret_cast<const uint16_t*>(q.data_ptr());
  a.q_row = q.stride(0);
  a.q_head = q.stride(1);
  a.k = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  a.v = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
  a.k_sb = k_cache.stride(0);
  a.k_st = k_cache.stride(1);
  a.k_sh = k_cache.stride(2);
  a.v_sb = v_cache.stride(0);
  a.v_st = v_cache.stride(1);
  a.v_sh = v_cache.stride(2);
  if (kvt == KV_I8PTH) {
    a.ks = k_scale->data_ptr<float>();
    a.vs = v_scale->data_ptr<float>();
    a.ks_sb = k_scale->stride(0);
    a.ks_st = k_scale->stride(1);
    a.ks_sh = k_scale->stride(2);
    a.vs_sb = v_scale->stride(0);
    a.vs_st = v_scale->stride(1);
    a.vs_sh = v_scale->stride(2);
  }
  a.indices = indices.data_ptr<int32_t>();
  a.idx_stride = indices.stride(0);
  a.W = W;
  a.block_table = block_table.data_ptr<int32_t>();
  a.bt_stride = block_table.stride(0);
  a.pt_width = (int)block_table.size(1);
  a.token_to_req = token_to_req.data_ptr<int32_t>();
  a.num_rows = (int)rows;
  a.num_reqs = (int)block_table.size(0);
  a.page = page;
  a.num_pages = (int)k_cache.size(0);
  a.u_blk = u_blk;
  a.u_mask = u_mask;
  a.u_cnt = u_cnt;
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.o_row = out.stride(0);
  a.o_head = out.stride(1);
  a.gate = reinterpret_cast<const uint16_t*>(gate.data_ptr());
  a.g_row = gate.stride(0);
  a.g_head = gate.stride(1);
  a.G = G;
  a.num_kv_heads = num_kv_heads;
  a.nslice = (int)((tile_rows * G + 7) / 8);
  a.score_scale = (float)(softmax_scale * 1.4426950408889634);
  a.output_scale = (float)output_scale;
  const size_t slm_bytes = attn_slm_bytes(a.nslice);
  const size_t slm_max =
      queue.get_device().get_info<sycl::info::device::local_mem_size>();
  TORCH_CHECK(
      slm_bytes <= slm_max, "qsa_union_prefill: ", slm_bytes,
      " B of SLM needed, the device has ", slm_max,
      "; use tile_rows 4");
  const int wgs = attn_wg_size(a.nslice);
  const int64_t groups = tiles * num_kv_heads;

#define QSA_UNION_ATTN(KVT, RV)                                              \
  queue.submit([&](sycl::handler& cgh) {                                     \
    sycl::local_accessor<uint8_t, 1> slm(sycl::range<1>(slm_bytes), cgh);    \
    UnionAttn<KVT, RV> k{a, slm};                                            \
    cgh.parallel_for(sycl::nd_range<1>(groups * wgs, wgs), k);               \
  })
#define QSA_UNION_ATTN_R(KVT) \
  if (tile_rows == 4)         \
    QSA_UNION_ATTN(KVT, 4);   \
  else                        \
    QSA_UNION_ATTN(KVT, 8);
  if (kvt == KV_BF16) {
    QSA_UNION_ATTN_R(KV_BF16)
  } else if (kvt == KV_FP8) {
    QSA_UNION_ATTN_R(KV_FP8)
  } else {
    QSA_UNION_ATTN_R(KV_I8PTH)
  }
#undef QSA_UNION_ATTN_R
#undef QSA_UNION_ATTN
}
