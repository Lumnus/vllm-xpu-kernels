// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Qwen4Exp QSA prefill over the union of a query tile's selected blocks.
//
// attn2 (the Triton kernel in vLLM) gathers each query row's own 2,048
// selected K/V tokens and writes FP32 partials per 32-token tile; nothing is
// reused across rows. Neighbouring rows of a prefill share part of their
// selection, so this path:
//
// 1. UnionBuild, one work-group per tile of R consecutive rows: hashes every
//    selected physical token of the tile's rows into SLM by 4-token block
//    (the indexer selects whole 4-token groups plus an open-group tail), with
//    one bit per (tile row, token in block), then sorts the blocks by id so
//    the order (and the FP32 summation order downstream) is deterministic.
//    The tile's union list (block id, 32-bit row/token mask) and its count go
//    to a workspace. A tile whose union does not fit is marked (count -1).
// 2. UnionAttn, one work-group per (tile, KV head): stages 32 union tokens
//    at a time in SLM (K as BF16 rows, V VNNI-packed, dequantized from the
//    cache dtype), and every pair of subgroups runs 8 (row, head) query rows
//    of the tile against them with DPAS: S = Q.K^T, the per-row mask from
//    the bits, an online softmax in FP32 and O += P.V, each subgroup of the
//    pair holding a [8 x 128] FP32 half of the accumulator in registers
//    (256-GRF mode). No partials are written. The
//    epilogue is attn2's: O * output_scale / l, rounded to BF16, times the
//    FP32 sigmoid of the gate, stored as BF16. A marked tile runs row by row
//    over each row's own selection (the same code with a one-row mask).
//
// Each row's softmax runs over exactly its own selection (keys outside it
// are masked to -inf), so the result is attn2's up to FP32 order: Q.K in
// BF16 (an fp8 or int8 cache widens exactly), P.V in FP16 for an fp8 cache
// and BF16 otherwise, int8 per-token-head scales applied as attn2 applies
// them (K scale on the scores, V scale on P before the dot).
//
// The DPAS operand layouts and the P -> A shuffle are those of the
// mono-decode attention (csrc/xpu/mono_decode/xe_2/mono_layers.hpp). With
// QSA_UNION_EMULATE_DPAS (host tests on a SYCL CPU device) the DPAS is
// emulated with sub-group shuffles in the same layouts.
#pragma once

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

#if !defined(QSA_UNION_EMULATE_DPAS)
  #include <sycl/ext/intel/experimental/grf_size_properties.hpp>
  #define QSA_UNION_GRF256 1
  #if defined(__SYCL_DEVICE_ONLY__)
    #define QSA_UNION_NATIVE_DPAS 1
  #endif
  // the accumulator and the softmax state must stay in registers
  #define QSA_UNROLL _Pragma("unroll")
  #define QSA_EMU_NOINLINE
#else
  // the CPU emulation keeps loops rolled so the JIT stays small
  #define QSA_UNROLL
  #define QSA_EMU_NOINLINE [[clang::noinline]]
#endif

namespace vllm {
namespace qsa_union {

constexpr int SG = 16;        // sub-group size
constexpr int HD = 256;       // head_dim
constexpr int NTOK = 32;      // union tokens staged per iteration
constexpr int KP = HD + 16;   // SLM K row pitch, 16-bit elements
constexpr int KV_BF16 = 0;    // K/V BF16
constexpr int KV_FP8 = 1;     // K/V fp8 e4m3, per-tensor scale folded by caller
constexpr int KV_I8PTH = 2;   // int8 K/V, fp32 scale per (token, KV head)
constexpr int32_t EMPTY = 0x7fffffff;

// Union capacity of one tile (entries of the workspace list). The indexer
// gives a row at most 512 whole blocks plus one open-group block.
template <int R>
constexpr int cap_of() {
  return R * 520;
}
// SLM hash slots (power of two, load <= ~0.5 at the capacity).
template <int R>
constexpr int hash_slots() {
  return R <= 4 ? 4096 : 8192;
}

typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int v8u __attribute__((ext_vector_type(8)));
typedef unsigned int v4u __attribute__((ext_vector_type(4)));


inline float bf16_bits_to_float(uint32_t b) {
  return sycl::bit_cast<float>(b << 16);
}
inline float f16_bits_to_float(uint32_t b) {
  return (float)sycl::bit_cast<sycl::half>((uint16_t)b);
}
inline uint16_t float_to_bf16_bits(float f) {
  return sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(f));
}
inline uint16_t float_to_f16_bits(float f) {
  return sycl::bit_cast<uint16_t>(sycl::half(f));
}
// e4m3fn (bias 7, no inf, 0x7f/0xff NaN) to float; exact.
inline float fp8e4m3_to_float(uint8_t v) {
  const uint32_t s = v >> 7, e = (v >> 3) & 15, m = v & 7;
  float r;
  if (e == 0)
    r = (float)m * 0.001953125f;  // m * 2^-9
  else if (e == 15 && m == 7)
    r = NAN;
  else
    r = sycl::ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
  return s ? -r : r;
}

// d[8 rows x 16 cols] (lane = column, element i = row i) += a . b
//   a: [8 x 16] 16-bit, lane l element j = (A[2j + l/8][2(l%8)], ...+1)
//   b: [16 x 16] 16-bit VNNI, lane n element p = (B[2p][n], B[2p + 1][n])
template <bool FP16>
QSA_EMU_NOINLINE inline void dpas(
    sycl::sub_group sg, v8f& d, const v4u& a, const v8u& b) {
#ifdef QSA_UNION_NATIVE_DPAS
  (void)sg;
  if constexpr (FP16) {
    asm("{\n"
        ".decl DST     v_type=G type=f num_elts=128 alias=<%0,0>\n"
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
        ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
        "dpas.hf.hf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
        "}\n"
        : "+rw"(d)
        : "rw"(a), "rw"(b));
  } else {
    asm("{\n"
        ".decl DST     v_type=G type=f num_elts=128 alias=<%0,0>\n"
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
        ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
        "dpas.bf.bf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
        "}\n"
        : "+rw"(d)
        : "rw"(a), "rw"(b));
  }
#else
  for (int i = 0; i < 8; ++i) {
    float acc = 0.f;
    for (int k = 0; k < 16; ++k) {
      const uint32_t aw = sycl::select_from_group(
          sg, (uint32_t)a[i >> 1], (uint32_t)((i & 1) * 8 + (k >> 1)));
      const uint32_t ah = (k & 1) ? (aw >> 16) : (aw & 0xffffu);
      const uint32_t bw = b[k >> 1];
      const uint32_t bh = (k & 1) ? (bw >> 16) : (bw & 0xffffu);
      if constexpr (FP16)
        acc += f16_bits_to_float(ah) * f16_bits_to_float(bh);
      else
        acc += bf16_bits_to_float(ah) * bf16_bits_to_float(bh);
    }
    d[i] += acc;
  }
#endif
}

inline uint32_t hash_block(int32_t blk, int log2_slots) {
  return ((uint32_t)blk * 2654435761u) >> (32 - log2_slots);
}

// ---------------------------------------------------------------------------
// 1. Union of a tile's selected blocks.
// ---------------------------------------------------------------------------
template <int R>
struct UnionBuild {
  static constexpr int HS = hash_slots<R>();
  static constexpr int LOG2_HS = R <= 4 ? 12 : 13;
  static constexpr int CAP = cap_of<R>();
  static_assert(R * 4 <= 32, "one 32-bit mask word per block");

  const int32_t* indices;  // [rows, W + 1] logical tokens, count column last
  int64_t idx_stride;
  int W;
  const int32_t* block_table;  // [requests, PT]
  int64_t bt_stride;
  int pt_width;
  const int32_t* token_to_req;  // [rows]
  int num_rows;
  int num_reqs;
  int page;
  int num_pages;
  int32_t* u_blk;    // [tiles, CAP] physical 4-token block ids, ascending
  uint32_t* u_mask;  // [tiles, CAP] bit r*4 + t: tile row r takes token t
  int32_t* u_cnt;    // [tiles] union size, -1 when it did not fit
  sycl::local_accessor<int32_t, 1> keys;
  sycl::local_accessor<uint32_t, 1> masks;
  sycl::local_accessor<int32_t, 1> misc;  // [0] count, [1] overflow

  void operator() [[sycl::reqd_sub_group_size(SG)]] (
      sycl::nd_item<1> it) const {
    const int tile = it.get_group(0);
    const int lid = it.get_local_linear_id();
    const int wgs = it.get_local_range(0);
    auto grp = it.get_group();
    for (int i = lid; i < HS; i += wgs) {
      keys[i] = EMPTY;
      masks[i] = 0u;
    }
    if (lid == 0) {
      misc[0] = 0;
      misc[1] = 0;
    }
    sycl::group_barrier(grp);

    for (int rr = 0; rr < R; ++rr) {
      const int row = tile * R + rr;
      if (row >= num_rows) break;
      const int32_t* irow = indices + (int64_t)row * idx_stride;
      const int req = token_to_req[row];
      if (req < 0 || req >= num_reqs) continue;
      int cnt = irow[W];
      cnt = cnt < W ? cnt : W;
      for (int j = lid; j < cnt; j += wgs) {
        const int32_t t = irow[j];
        if (t < 0) continue;
        const int lp = t / page;
        if (lp >= pt_width) continue;
        const int32_t pp = block_table[(int64_t)req * bt_stride + lp];
        if (pp < 0 || pp >= num_pages) continue;
        const int64_t phys = (int64_t)pp * page + (t % page);
        const int32_t blk = (int32_t)(phys >> 2);
        const uint32_t bit = 1u << (rr * 4 + (int)(phys & 3));
        uint32_t h = hash_block(blk, LOG2_HS);
        bool done = false;
        for (int probe = 0; probe < HS; ++probe) {
          sycl::atomic_ref<
              int32_t,
              sycl::memory_order::relaxed,
              sycl::memory_scope::work_group,
              sycl::access::address_space::local_space>
              kref(keys[h]);
          int32_t expected = EMPTY;
          if (kref.compare_exchange_strong(expected, blk) ||
              expected == blk) {
            if (expected == EMPTY) {
              sycl::atomic_ref<
                  int32_t,
                  sycl::memory_order::relaxed,
                  sycl::memory_scope::work_group,
                  sycl::access::address_space::local_space>(misc[0])
                  .fetch_add(1);
            }
            sycl::atomic_ref<
                uint32_t,
                sycl::memory_order::relaxed,
                sycl::memory_scope::work_group,
                sycl::access::address_space::local_space>(masks[h])
                .fetch_or(bit);
            done = true;
            break;
          }
          h = (h + 1) & (HS - 1);
        }
        if (!done) misc[1] = 1;
      }
    }
    sycl::group_barrier(grp);
    const int count = misc[0];
    if (misc[1] != 0 || count > CAP) {
      if (lid == 0) u_cnt[tile] = -1;
      return;  // uniform: every work-item reads the same SLM words
    }
    // Bitonic sort of the slots by block id (EMPTY sorts last): a
    // deterministic union order whatever the insertion order was.
    for (int k = 2; k <= HS; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int i = lid; i < HS; i += wgs) {
          const int ixj = i ^ j;
          if (ixj > i) {
            const bool up = (i & k) == 0;
            const int32_t a = keys[i], b = keys[ixj];
            if ((a > b) == up) {
              keys[i] = b;
              keys[ixj] = a;
              const uint32_t ma = masks[i];
              masks[i] = masks[ixj];
              masks[ixj] = ma;
            }
          }
        }
        sycl::group_barrier(grp);
      }
    }
    for (int i = lid; i < count; i += wgs) {
      u_blk[(int64_t)tile * CAP + i] = keys[i];
      u_mask[(int64_t)tile * CAP + i] = masks[i];
    }
    if (lid == 0) u_cnt[tile] = count;
  }
};

// ---------------------------------------------------------------------------
// 2. Attention of a tile over its union.
// ---------------------------------------------------------------------------
struct AttnArgs {
  const uint16_t* q;  // bf16 [rows, Hq, 256]
  int64_t q_row, q_head;
  const uint8_t* k;  // cache dtype, strides in elements
  const uint8_t* v;
  int64_t k_sb, k_st, k_sh;
  int64_t v_sb, v_st, v_sh;
  const float* ks;  // int8 per-token-head scales (else null)
  const float* vs;
  int64_t ks_sb, ks_st, ks_sh;
  int64_t vs_sb, vs_st, vs_sh;
  const int32_t* indices;
  int64_t idx_stride;
  int W;
  const int32_t* block_table;
  int64_t bt_stride;
  int pt_width;
  const int32_t* token_to_req;
  int num_rows, num_reqs, page, num_pages;
  const int32_t* u_blk;
  const uint32_t* u_mask;
  const int32_t* u_cnt;
  uint16_t* out;  // bf16 [rows, Hq, 256]
  int64_t o_row, o_head;
  const uint16_t* gate;  // bf16 [rows, Hq, 256]
  int64_t g_row, g_head;
  int G;            // query heads per KV head
  int num_kv_heads;
  int nslice;       // 8-row query slices = ceil(R * G / 8); 2 subgroups each
  float score_scale;   // softmax_scale * log2(e)
  float output_scale;
};

// Two subgroups per 8-row slice, each owning 128 of the 256 output dims: the
// [8 x 128] FP32 accumulator is 64 GRF, so the operand loads the scheduler
// hoists fit in the 256-GRF file (a [8 x 256] accumulator per subgroup
// spilled ~12.6 KB a thread in the bmg-g31 build). Both compute the same
// 8 x 16 scores (Q.K over all 256 dims), as the mono-decode attention does.
inline int attn_wg_size(int nslice) { return nslice * 2 * SG; }

inline size_t attn_slm_bytes(int nslice) {
  return (size_t)nslice * 16 * 16 * 4 * 4  // Q packed in the DPAS A layout
         + (size_t)NTOK * KP * 2        // K rows, BF16
         + (size_t)(NTOK / 2) * HD * 4  // V, VNNI pairs of tokens
         + (size_t)NTOK * 4 * 3         // per token: row bits, k scale, v scale
         + (size_t)NTOK * 8 * 2;        // per token: K and V element offsets
}

template <int KVT, int R>
struct UnionAttn {
  AttnArgs a;
  sycl::local_accessor<uint8_t, 1> slm;

#ifdef QSA_UNION_GRF256
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
  }
#endif

  static constexpr bool FP16V = KVT == KV_FP8;

  inline uint16_t k_bits(const uint8_t* p, int d) const {
    if constexpr (KVT == KV_BF16) {
      return reinterpret_cast<const uint16_t*>(p)[d];
    } else if constexpr (KVT == KV_FP8) {
      return float_to_bf16_bits(fp8e4m3_to_float(p[d]));
    } else {
      return float_to_bf16_bits((float)(int8_t)p[d]);
    }
  }
  inline uint16_t v_bits(const uint8_t* p, int d) const {
    if constexpr (KVT == KV_BF16) {
      return reinterpret_cast<const uint16_t*>(p)[d];
    } else if constexpr (KVT == KV_FP8) {
      return float_to_f16_bits(fp8e4m3_to_float(p[d]));
    } else {
      return float_to_bf16_bits((float)(int8_t)p[d]);
    }
  }

  void operator() [[sycl::reqd_sub_group_size(SG)]] (
      sycl::nd_item<1> it) const {
    constexpr int CAP = cap_of<R>();
    constexpr int ESZ = KVT == KV_BF16 ? 2 : 1;
    const int wg = it.get_group(0);
    const int tile = wg / a.num_kv_heads;
    const int kvh = wg % a.num_kv_heads;
    const int lid = it.get_local_linear_id();
    const int wgs = it.get_local_range(0);
    sycl::sub_group sg = it.get_sub_group();
    const int sgid = sg.get_group_linear_id();
    const int s = sgid >> 1;   // 8-row query slice
    const int dh = sgid & 1;   // output dims dh * 128 .. + 127
    const int lane = sg.get_local_linear_id();
    auto grp = it.get_group();
    const int G = a.G;
    const int MROWS = R * G;

    uint8_t* base = &slm[0];
    uint32_t* qpk = reinterpret_cast<uint32_t*>(base);
    uint16_t* Ks = reinterpret_cast<uint16_t*>(base + (size_t)a.nslice * 4096);
    uint16_t* Vp16 = Ks + NTOK * KP;  // [NTOK/2][HD][2]
    const uint32_t* Vp32 = reinterpret_cast<const uint32_t*>(Vp16);
    uint32_t* t_bits = reinterpret_cast<uint32_t*>(Vp16 + (NTOK / 2) * HD * 2);
    float* t_ks = reinterpret_cast<float*>(t_bits + NTOK);
    float* t_vs = t_ks + NTOK;
    int64_t* t_koff = reinterpret_cast<int64_t*>(t_vs + NTOK);
    int64_t* t_voff = t_koff + NTOK;

    // Row validity of this tile's rows (bit r).
    uint32_t row_ok = 0;
    for (int r = 0; r < R; ++r)
      if (tile * R + r < a.num_rows) row_ok |= 1u << r;

    // Q of the slice's 8 (row, head) query rows, packed in the A layout; the
    // slice's two subgroups pack half the dims each.
    if (s < a.nslice) {
      for (int kt = dh * 8; kt < dh * 8 + 8; ++kt) {
        for (int j = 0; j < 4; ++j) {
          const int m = s * 8 + 2 * j + (lane >> 3);
          const int r = m / G;
          uint32_t w = 0;
          if (m < MROWS && ((row_ok >> r) & 1)) {
            const int head = kvh * G + (m % G);
            const uint16_t* qr = a.q + (int64_t)(tile * R + r) * a.q_row +
                                 (int64_t)head * a.q_head;
            const int d = kt * 16 + 2 * (lane & 7);
            w = (uint32_t)qr[d] | ((uint32_t)qr[d + 1] << 16);
          }
          qpk[(s * 256 + kt * 16 + lane) * 4 + j] = w;
        }
      }
    }

    // Per subgroup: running max, lane-partial sums, the accumulator.
    float mrow[8], lrow[8];
    v8f O[8];  // dims dh * 128 + nt * 16 + lane
QSA_UNROLL
    for (int i = 0; i < 8; ++i) {
      mrow[i] = -INFINITY;
      lrow[i] = 0.f;
    }
QSA_UNROLL
    for (int nt = 0; nt < 8; ++nt) O[nt] = v8f(0.f);
    // Tile row of each element (8 query rows of the subgroup).
    int erow[8];
    bool eok[8];
QSA_UNROLL
    for (int i = 0; i < 8; ++i) {
      const int m = s * 8 + i;
      erow[i] = m / G;
      eok[i] = s < a.nslice && m < MROWS && ((row_ok >> erow[i]) & 1);
    }

    const int ucnt = a.u_cnt[tile];
    const bool fallback = ucnt < 0;
    // Main path: one pass over the union. Fallback: one pass per row over
    // that row's own selection (rows not in the pass are masked out).
    const int passes = fallback ? R : 1;
    for (int pass = 0; pass < passes; ++pass) {
      int ntoks;  // union tokens (main) or the row's selected tokens
      const int32_t* irow = nullptr;
      int req = -1;
      if (!fallback) {
        ntoks = ucnt * 4;
      } else {
        const int row = tile * R + pass;
        if (row >= a.num_rows) break;  // uniform
        irow = a.indices + (int64_t)row * a.idx_stride;
        req = a.token_to_req[row];
        int c = irow[a.W];
        ntoks = c < a.W ? c : a.W;
        if (req < 0 || req >= a.num_reqs) ntoks = 0;
      }
      for (int t0 = 0; t0 < ntoks; t0 += NTOK) {
        sycl::group_barrier(grp);  // previous stage fully consumed
        // ---- stage A: token addresses, row bits, scales
        for (int t = lid; t < NTOK; t += wgs) {
          uint32_t bits = 0;
          int64_t pp = -1, off = 0;
          if (!fallback) {
            const int ui = (t0 + t) >> 2;
            if (ui < ucnt) {
              const int32_t blk = a.u_blk[(int64_t)tile * CAP + ui];
              const uint32_t mw = a.u_mask[(int64_t)tile * CAP + ui];
              const int q4 = (t0 + t) & 3;
              for (int r = 0; r < R; ++r)
                if ((mw >> (r * 4 + q4)) & 1) bits |= 1u << r;
              const int64_t phys = (int64_t)blk * 4 + q4;
              pp = phys / a.page;
              off = phys % a.page;
            }
          } else if (t0 + t < ntoks) {
            const int32_t lt = irow[t0 + t];
            if (lt >= 0) {
              const int lp = lt / a.page;
              if (lp < a.pt_width) {
                const int32_t p =
                    a.block_table[(int64_t)req * a.bt_stride + lp];
                if (p >= 0 && p < a.num_pages) {
                  pp = p;
                  off = lt % a.page;
                  bits = 1u << pass;
                }
              }
            }
          }
          if (bits == 0) pp = -1;
          bits &= row_ok;
          t_bits[t] = bits;
          t_koff[t] =
              pp < 0 ? -1 : pp * a.k_sb + off * a.k_st + (int64_t)kvh * a.k_sh;
          t_voff[t] =
              pp < 0 ? -1 : pp * a.v_sb + off * a.v_st + (int64_t)kvh * a.v_sh;
          float ksc = 1.f, vsc = 1.f;
          if constexpr (KVT == KV_I8PTH) {
            if (pp >= 0) {
              ksc = a.ks[pp * a.ks_sb + off * a.ks_st + (int64_t)kvh * a.ks_sh];
              vsc = a.vs[pp * a.vs_sb + off * a.vs_st + (int64_t)kvh * a.vs_sh];
            }
          }
          t_ks[t] = ksc;
          t_vs[t] = vsc;
        }
        sycl::group_barrier(grp);
        // ---- stage B: K rows (BF16) and V (VNNI pairs), zeros for holes
        for (int e = lid; e < NTOK * (HD / 16); e += wgs) {
          const int t = e >> 4;
          const int c = (e & 15) * 16;
          const int64_t ko = t_koff[t];
          uint16_t* kd = Ks + t * KP + c;
          uint16_t* vd = Vp16 + ((size_t)(t >> 1) * HD + c) * 2 + (t & 1);
          if (ko < 0) {
            for (int d = 0; d < 16; ++d) {
              kd[d] = 0;
              vd[d * 2] = 0;
            }
          } else {
            const uint8_t* kp = a.k + ko * ESZ + (int64_t)c * ESZ;
            const uint8_t* vp = a.v + t_voff[t] * ESZ + (int64_t)c * ESZ;
            for (int d = 0; d < 16; ++d) {
              kd[d] = k_bits(kp, d);
              vd[d * 2] = v_bits(vp, d);
            }
          }
        }
        sycl::group_barrier(grp);
        // ---- compute: two steps of 16 tokens
        if (s < a.nslice) {
QSA_UNROLL
          for (int st = 0; st < NTOK / 16; ++st) {
            const int tb = st * 16;
            v8f S = v8f(0.f);
            const uint32_t* krow =
                reinterpret_cast<const uint32_t*>(Ks + (tb + lane) * KP);
QSA_UNROLL
            for (int kt = 0; kt < 16; ++kt) {
              const v4u qa =
                  *reinterpret_cast<const v4u*>(qpk + (s * 256 + kt * 16 + lane) * 4);
              v8u bk;
QSA_UNROLL
              for (int p = 0; p < 8; ++p) bk[p] = krow[kt * 8 + p];
              dpas<false>(sg, S, qa, bk);
            }
            const uint32_t tbits = t_bits[tb + lane];
            const float ksc = t_ks[tb + lane];
            const float vsc = t_vs[tb + lane];
            float sv[8];
QSA_UNROLL
            for (int i = 0; i < 8; ++i) {
              const bool ok = eok[i] && ((tbits >> erow[i]) & 1);
              sv[i] = ok ? S[i] * ksc * a.score_scale : -INFINITY;
            }
            float alpha[8];
QSA_UNROLL
            for (int i = 0; i < 8; ++i) {
              const float mn = sycl::fmax(
                  mrow[i],
                  sycl::reduce_over_group(sg, sv[i], sycl::maximum<float>()));
              alpha[i] = mn == -INFINITY ? 1.f : sycl::exp2(mrow[i] - mn);
              mrow[i] = mn;
              lrow[i] *= alpha[i];
            }
QSA_UNROLL
            for (int nt = 0; nt < 8; ++nt)
QSA_UNROLL
              for (int i = 0; i < 8; ++i) O[nt][i] *= alpha[i];
            uint32_t pv[8];
QSA_UNROLL
            for (int i = 0; i < 8; ++i) {
              const float p = (mrow[i] == -INFINITY || sv[i] == -INFINITY)
                                  ? 0.f
                                  : sycl::exp2(sv[i] - mrow[i]);
              lrow[i] += p;
              const float pw = KVT == KV_I8PTH ? p * vsc : p;
              pv[i] = FP16V ? float_to_f16_bits(pw) : float_to_bf16_bits(pw);
            }
            // P (lane = token, element = row) -> A: lane l, element j =
            // P[2j + l/8][2(l%8) + {0,1}]
            v4u pa;
QSA_UNROLL
            for (int j = 0; j < 4; ++j) {
              const uint32_t t0_ = 2 * (lane & 7);
              const uint32_t a0 = sycl::select_from_group(sg, pv[2 * j], t0_);
              const uint32_t a1 =
                  sycl::select_from_group(sg, pv[2 * j + 1], t0_);
              const uint32_t b0 =
                  sycl::select_from_group(sg, pv[2 * j], t0_ + 1);
              const uint32_t b1 =
                  sycl::select_from_group(sg, pv[2 * j + 1], t0_ + 1);
              pa[j] = (lane < 8) ? (a0 | (b0 << 16)) : (a1 | (b1 << 16));
            }
            const uint32_t* vrow = Vp32 + (size_t)(tb >> 1) * HD + dh * 128;
QSA_UNROLL
            for (int nt = 0; nt < 8; ++nt) {
              v8u bv;
QSA_UNROLL
              for (int p = 0; p < 8; ++p) bv[p] = vrow[p * HD + nt * 16 + lane];
              dpas<FP16V>(sg, O[nt], pa, bv);
            }
          }
        }
      }
    }

    // ---- epilogue: O * output_scale / l -> BF16 -> * sigmoid(gate) -> BF16
    if (s < a.nslice) {
      float inv[8];
QSA_UNROLL
      for (int i = 0; i < 8; ++i) {
        const float l = sycl::reduce_over_group(sg, lrow[i], sycl::plus<float>());
        inv[i] = l > 0.f ? a.output_scale / sycl::fmax(l, 1.0e-20f) : 0.f;
      }
QSA_UNROLL
      for (int i = 0; i < 8; ++i) {
        if (!eok[i]) continue;
        const int m = s * 8 + i;
        const int row = tile * R + erow[i];
        const int head = kvh * G + (m % G);
        uint16_t* orow = a.out + (int64_t)row * a.o_row + (int64_t)head * a.o_head;
        const uint16_t* grow =
            a.gate + (int64_t)row * a.g_row + (int64_t)head * a.g_head;
QSA_UNROLL
        for (int nt = 0; nt < 8; ++nt) {
          const int d = dh * 128 + nt * 16 + lane;
          const float o = bf16_bits_to_float(float_to_bf16_bits(O[nt][i] * inv[i]));
          const float g = bf16_bits_to_float(grow[d]);
          orow[d] = float_to_bf16_bits(o * (1.f / (1.f + sycl::exp(-g))));
        }
      }
    }
  }
};

}  // namespace qsa_union
}  // namespace vllm
