// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host test of qsa_union_prefill.hpp on a SYCL CPU device (OpenCL CPU), with
// the DPAS emulated in its operand layouts (QSA_UNION_EMULATE_DPAS). Checks:
//   1. the union build against a brute-force union (ids, ascending order,
//      masks, count), and the overflow mark;
//   2. the attention against a double-precision reference of each row's own
//      selection (attn2's contract: BF16 rounding of the output, then the
//      FP32 sigmoid gate), for BF16, fp8 e4m3 and int8 per-token-head
//      caches, tile rows 4 and 8, G = 8 (Qwen4 TP2) and 12 (QFN TP2), rows
//      of several requests in one tile, holes, bad pages and empty rows;
//   3. the overflow fallback (row-by-row) against the same reference;
//   4. a mutation control: with the row mask ignored the check must fail.
// Build: icpx -fsycl -DQSA_UNION_EMULATE_DPAS -O2 -I csrc <this> -o t
// Exit code 0 when every case passes.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <vector>

#include "xpu/sycl/qsa_union_prefill.hpp"

using namespace vllm::qsa_union;

static uint16_t f2bf(float f) { return float_to_bf16_bits(f); }
static float bf2f(uint16_t b) { return bf16_bits_to_float(b); }

static uint8_t f2e4m3(float f) {
  // nearest e4m3 by search (test data only)
  uint8_t best = 0;
  float bd = 1e30f;
  for (int v = 0; v < 256; ++v) {
    if ((v & 0x7f) == 0x7f) continue;
    const float x = fp8e4m3_to_float((uint8_t)v);
    const float d = std::fabs(x - f);
    if (d < bd) {
      bd = d;
      best = (uint8_t)v;
    }
  }
  return best;
}

struct Case {
  const char* name;
  int kvt, R, G, hkv;
  bool scatter;      // unstructured selection (forces the overflow path)
  bool mutate;       // ignore the row mask in the reference (must fail)
};

static int run_case(sycl::queue& Q, const Case& c, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  // the scattered case needs a long context so a tile's union passes its
  // capacity (R * 520 blocks)
  const int page = 64, num_pages = c.scatter ? 420 : 40, PT = c.scatter ? 150 : 12;
  const int W = 2051;  // 512 blocks x 4 + 3 tail
  const int hq = c.G * c.hkv;
  // requests: lengths (context) and rows of each in the call
  std::vector<int> ctx = c.scatter ? std::vector<int>{9000, 8000, 7000}
                                   : std::vector<int>{700, 520, 300};
  std::vector<int> nrow = {9, 6, 5};
  // a small budget keeps the test fast: 64 blocks per row
  const int BUD = 64;
  int rows = 0;
  for (int n : nrow) rows += n;
  // block table: distinct shuffled pages, one request gets a bad page
  std::vector<int32_t> pages(num_pages);
  for (int i = 0; i < num_pages; ++i) pages[i] = i;
  std::shuffle(pages.begin(), pages.end(), rng);
  std::vector<int32_t> bt(3 * PT, -1);
  int pi = 0;
  for (int r = 0; r < 3; ++r)
    for (int p = 0; p < (ctx[r] + page - 1) / page; ++p) bt[r * PT + p] = pages[pi++];
  bt[1 * PT + 2] = num_pages + 5;  // bad page: tokens 128..191 of request 1
  // caches
  const int esz = c.kvt == KV_BF16 ? 2 : 1;
  const int64_t st = (int64_t)c.hkv * HD, sb = (int64_t)page * st;
  const size_t cache_el = (size_t)num_pages * sb;
  uint8_t* kc = sycl::malloc_shared<uint8_t>(cache_el * esz, Q);
  uint8_t* vc = sycl::malloc_shared<uint8_t>(cache_el * esz, Q);
  float* ksc = sycl::malloc_shared<float>((size_t)num_pages * page * c.hkv, Q);
  float* vsc = sycl::malloc_shared<float>((size_t)num_pages * page * c.hkv, Q);
  std::vector<float> kf(cache_el), vf(cache_el);  // dequantized values
  for (size_t i = 0; i < cache_el; ++i) {
    const float kx = U(rng) * 2.f, vx = U(rng) * 2.f;
    if (c.kvt == KV_BF16) {
      reinterpret_cast<uint16_t*>(kc)[i] = f2bf(kx);
      reinterpret_cast<uint16_t*>(vc)[i] = f2bf(vx);
      kf[i] = bf2f(f2bf(kx));
      vf[i] = bf2f(f2bf(vx));
    } else if (c.kvt == KV_FP8) {
      kc[i] = f2e4m3(kx);
      vc[i] = f2e4m3(vx);
      kf[i] = fp8e4m3_to_float(kc[i]);
      vf[i] = fp8e4m3_to_float(vc[i]);
    } else {
      const int ki = (int)std::lround(U(rng) * 127.f), vi = (int)std::lround(U(rng) * 127.f);
      kc[i] = (uint8_t)(int8_t)ki;
      vc[i] = (uint8_t)(int8_t)vi;
      kf[i] = (float)ki;
      vf[i] = (float)vi;
    }
  }
  for (int i = 0; i < num_pages * page * c.hkv; ++i) {
    ksc[i] = 0.01f + 0.02f * (U(rng) + 1.f);
    vsc[i] = 0.01f + 0.02f * (U(rng) + 1.f);
  }
  // q, gate, out
  const size_t qel = (size_t)rows * hq * HD;
  uint16_t* q = sycl::malloc_shared<uint16_t>(qel, Q);
  uint16_t* gate = sycl::malloc_shared<uint16_t>(qel, Q);
  uint16_t* out = sycl::malloc_shared<uint16_t>(qel, Q);
  for (size_t i = 0; i < qel; ++i) {
    q[i] = f2bf(U(rng));
    gate[i] = f2bf(U(rng) * 3.f);
    out[i] = 0xffff;  // NaN pattern: every row must be written
  }
  // selections: per row, BUD whole visible blocks (or scattered tokens) +
  // the open-group tail, -1 padded, count column last
  int32_t* idx = sycl::malloc_shared<int32_t>((size_t)rows * (W + 1), Q);
  int32_t* t2r = sycl::malloc_shared<int32_t>(rows, Q);
  std::vector<std::vector<int>> sel(rows);
  int row = 0;
  for (int r = 0; r < 3; ++r) {
    for (int i = 0; i < nrow[r]; ++i, ++row) {
      const int pos = ctx[r] - nrow[r] + i;
      t2r[row] = r;
      std::vector<int> toks;
      const int vis = (pos + 1) / 4;
      if (c.scatter) {
        std::vector<int> all(pos + 1);
        for (int t = 0; t <= pos; ++t) all[t] = t;
        std::shuffle(all.begin(), all.end(), rng);
        all.resize(std::min<int>(pos + 1, W));
        toks = all;
      } else {
        std::vector<int> blks(vis);
        for (int b = 0; b < vis; ++b) blks[b] = b;
        // neighbours share part of their selection: bias to a common subset
        std::shuffle(blks.begin(), blks.end(), std::mt19937(seed * 7 + r * 131 + i / 3));
        blks.resize(std::min(vis, BUD));
        std::shuffle(blks.begin(), blks.end(), rng);
        for (int b : blks)
          for (int t = 0; t < 4; ++t) toks.push_back(b * 4 + t);
        for (int t = vis * 4; t <= pos; ++t) toks.push_back(t);
      }
      if (row == 3) toks.clear();                    // empty row
      if (row == 5 && !toks.empty()) toks[0] = -1;   // hole
      int32_t* ir = idx + (size_t)row * (W + 1);
      for (int j = 0; j < W; ++j) ir[j] = j < (int)toks.size() ? toks[j] : -1;
      ir[W] = (int)toks.size();
      sel[row] = toks;
    }
  }
  int32_t* btd = sycl::malloc_shared<int32_t>(bt.size(), Q);
  std::copy(bt.begin(), bt.end(), btd);
  const int R = c.R;
  const int tiles = (rows + R - 1) / R;
  const int cap = R == 4 ? cap_of<4>() : cap_of<8>();
  int32_t* ws = sycl::malloc_shared<int32_t>((size_t)tiles * (2 * cap + 1), Q);
  int32_t* u_blk = ws;
  uint32_t* u_mask = reinterpret_cast<uint32_t*>(ws + (size_t)tiles * cap);
  int32_t* u_cnt = ws + (size_t)2 * tiles * cap;

  auto launch_build = [&](auto rtag) {
    constexpr int RV = decltype(rtag)::value;
    Q.submit([&](sycl::handler& h) {
       using K = UnionBuild<RV>;
       sycl::local_accessor<int32_t, 1> keys(sycl::range<1>(K::HS), h);
       sycl::local_accessor<uint32_t, 1> masks(sycl::range<1>(K::HS), h);
       sycl::local_accessor<int32_t, 1> misc(sycl::range<1>(2), h);
       K k{idx, W + 1, W, btd, PT, PT, t2r, rows, 3, page, num_pages,
           u_blk, u_mask, u_cnt, keys, masks, misc};
       h.parallel_for(sycl::nd_range<1>((size_t)tiles * 64, 64), k);
     }).wait();
  };
  if (R == 4)
    launch_build(std::integral_constant<int, 4>{});
  else
    launch_build(std::integral_constant<int, 8>{});

  int fails = 0;
  // 1. union check (brute force)
  for (int t = 0; t < tiles; ++t) {
    std::map<int, uint32_t> ref;
    size_t ntok = 0;
    for (int rr = 0; rr < R; ++rr) {
      const int rw = t * R + rr;
      if (rw >= rows) break;
      for (int tok : sel[rw]) {
        if (tok < 0) continue;
        const int lp = tok / page;
        const int pp = bt[t2r[rw] * PT + lp];
        if (lp >= PT || pp < 0 || pp >= num_pages) continue;
        const int64_t phys = (int64_t)pp * page + tok % page;
        ref[(int)(phys >> 2)] |= 1u << (rr * 4 + (int)(phys & 3));
        ++ntok;
      }
    }
    const bool over = c.scatter && ref.size() > (size_t)UnionBuild<4>::HS / 2;
    if (u_cnt[t] < 0) {
      if (!c.scatter) {
        printf("  tile %d: unexpected overflow\n", t);
        ++fails;
      }
      continue;
    }
    if (u_cnt[t] != (int)ref.size()) {
      printf("  tile %d: count %d != %zu\n", t, u_cnt[t], ref.size());
      ++fails;
      continue;
    }
    int i = 0;
    for (auto& kv : ref) {
      if (u_blk[(size_t)t * cap + i] != kv.first || u_mask[(size_t)t * cap + i] != kv.second) {
        printf("  tile %d entry %d: (%d,%08x) != (%d,%08x)\n", t, i,
               u_blk[(size_t)t * cap + i], u_mask[(size_t)t * cap + i], kv.first, kv.second);
        ++fails;
        break;
      }
      ++i;
    }
    (void)over;
  }
  int overflowed = 0;
  for (int t = 0; t < tiles; ++t) overflowed += u_cnt[t] < 0;

  // 2. attention
  AttnArgs a{};
  a.q = q;
  a.q_row = (int64_t)hq * HD;
  a.q_head = HD;
  a.k = kc;
  a.v = vc;
  a.k_sb = sb; a.k_st = st; a.k_sh = HD;
  a.v_sb = sb; a.v_st = st; a.v_sh = HD;
  if (c.kvt == KV_I8PTH) {
    a.ks = ksc;
    a.vs = vsc;
    a.ks_sb = (int64_t)page * c.hkv; a.ks_st = c.hkv; a.ks_sh = 1;
    a.vs_sb = (int64_t)page * c.hkv; a.vs_st = c.hkv; a.vs_sh = 1;
  }
  a.indices = idx; a.idx_stride = W + 1; a.W = W;
  a.block_table = btd; a.bt_stride = PT; a.pt_width = PT;
  a.token_to_req = t2r; a.num_rows = rows; a.num_reqs = 3;
  a.page = page; a.num_pages = num_pages;
  a.u_blk = u_blk; a.u_mask = u_mask; a.u_cnt = u_cnt;
  a.out = out; a.o_row = (int64_t)hq * HD; a.o_head = HD;
  a.gate = gate; a.g_row = (int64_t)hq * HD; a.g_head = HD;
  a.G = c.G; a.num_kv_heads = c.hkv;
  a.nslice = (R * c.G + 7) / 8;
  const float softmax_scale = 1.f / 16.f, output_scale = 0.75f;
  a.score_scale = softmax_scale * 1.4426950408889634f;
  a.output_scale = output_scale;
  const size_t slm = attn_slm_bytes(a.nslice);
  const int wgs = attn_wg_size(a.nslice);
  auto launch_attn = [&](auto kvtag, auto rtag) {
    constexpr int KV = decltype(kvtag)::value;
    constexpr int RV = decltype(rtag)::value;
    Q.submit([&](sycl::handler& h) {
       sycl::local_accessor<uint8_t, 1> s(sycl::range<1>(slm), h);
       UnionAttn<KV, RV> k{a, s};
       h.parallel_for(sycl::nd_range<1>((size_t)tiles * c.hkv * wgs, wgs), k);
     }).wait();
  };
  auto dispatch_r = [&](auto kvtag) {
    if (R == 4) launch_attn(kvtag, std::integral_constant<int, 4>{});
    else launch_attn(kvtag, std::integral_constant<int, 8>{});
  };
  if (c.kvt == KV_BF16) dispatch_r(std::integral_constant<int, KV_BF16>{});
  else if (c.kvt == KV_FP8) dispatch_r(std::integral_constant<int, KV_FP8>{});
  else dispatch_r(std::integral_constant<int, KV_I8PTH>{});

  // reference
  double max_err = 0.0, max_ref = 0.0;
  int bad = 0;
  for (int rw = 0; rw < rows; ++rw) {
    const int req = t2r[rw];
    // the rows of the tile (mutation: every tile row's tokens count)
    std::vector<int> toks;
    if (c.mutate) {
      const int t = rw / R;
      for (int rr = 0; rr < R && t * R + rr < rows; ++rr)
        if (t2r[t * R + rr] == req)
          for (int x : sel[t * R + rr]) toks.push_back(x);
      std::sort(toks.begin(), toks.end());
      toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
    } else {
      toks = sel[rw];
    }
    for (int h = 0; h < hq; ++h) {
      const int kvh = h / c.G;
      std::vector<double> sc;
      std::vector<int64_t> off;
      std::vector<double> ks, vs;
      for (int tok : toks) {
        if (tok < 0) continue;
        const int lp = tok / page;
        if (lp >= PT) continue;
        const int pp = bt[req * PT + lp];
        if (pp < 0 || pp >= num_pages) continue;
        const int64_t o = (int64_t)pp * sb + (int64_t)(tok % page) * st + (int64_t)kvh * HD;
        const int64_t so = ((int64_t)pp * page + tok % page) * c.hkv + kvh;
        double d = 0;
        for (int e = 0; e < HD; ++e)
          d += (double)bf2f(q[((size_t)rw * hq + h) * HD + e]) * kf[o + e];
        const double k_s = c.kvt == KV_I8PTH ? ksc[so] : 1.0;
        sc.push_back(d * k_s * softmax_scale);
        off.push_back(o);
        vs.push_back(c.kvt == KV_I8PTH ? vsc[so] : 1.0);
      }
      double mx = -1e300;
      for (double x : sc) mx = std::max(mx, x);
      double l = 0;
      std::vector<double> p(sc.size());
      for (size_t j = 0; j < sc.size(); ++j) l += (p[j] = std::exp(sc[j] - mx));
      for (int e = 0; e < HD; ++e) {
        double o = 0;
        for (size_t j = 0; j < sc.size(); ++j) o += p[j] * vs[j] * vf[off[j] + e];
        o = l > 0 ? o * output_scale / l : 0.0;
        const float ob = bf2f(f2bf((float)o));
        const float g = bf2f(gate[((size_t)rw * hq + h) * HD + e]);
        const double ref = (double)ob * (1.0 / (1.0 + std::exp(-(double)g)));
        const double got = bf2f(out[((size_t)rw * hq + h) * HD + e]);
        const double err = std::fabs(got - ref);
        if (!(err <= 2e-2 + 2e-2 * std::fabs(ref))) ++bad;
        if (!(err <= max_err)) max_err = err;  // NaN propagates
        max_ref = std::max(max_ref, std::fabs(ref));
      }
    }
  }
  const bool pass = bad == 0 && fails == 0;
  printf("%-34s rows %d tiles %d overflowed %d union_fails %d bad %d max_err %.3g max|ref| %.3g -> %s\n",
         c.name, rows, tiles, overflowed, fails, bad, max_err, max_ref,
         c.mutate ? (pass ? "MUTANT SURVIVED" : "mutant killed") : (pass ? "PASS" : "FAIL"));
  sycl::free(kc, Q); sycl::free(vc, Q); sycl::free(ksc, Q); sycl::free(vsc, Q);
  sycl::free(q, Q); sycl::free(gate, Q); sycl::free(out, Q);
  sycl::free(idx, Q); sycl::free(t2r, Q); sycl::free(btd, Q); sycl::free(ws, Q);
  return c.mutate ? (pass ? 1 : 0) : (pass ? 0 : 1);
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  sycl::queue Q{sycl::cpu_selector_v};
  printf("device: %s\n", Q.get_device().get_info<sycl::info::device::name>().c_str());
  const Case cases[] = {
      {"bf16 R4 G8 (Qwen4 TP2)", KV_BF16, 4, 8, 1, false, false},
      {"bf16 R8 G8", KV_BF16, 8, 8, 1, false, false},
      {"fp8 R8 G8", KV_FP8, 8, 8, 1, false, false},
      {"fp8 R4 G4 hkv2 (Qwen4 TP1)", KV_FP8, 4, 4, 2, false, false},
      {"int8pth R8 G12 (QFN TP2)", KV_I8PTH, 8, 12, 1, false, false},
      {"int8pth R4 G6 hkv1 (QFN TP4)", KV_I8PTH, 4, 6, 1, false, false},
      {"bf16 R4 G8 scattered (overflow)", KV_BF16, 4, 8, 1, true, false},
      {"mutation: row mask ignored", KV_BF16, 8, 8, 1, false, true},
  };
  int rc = 0;
  uint32_t seed = 1234;
  for (const auto& c : cases) rc |= run_case(Q, c, seed++);
  printf(rc ? "NK-CPU-TEST FAIL\n" : "NK-CPU-TEST PASS\n");
  return rc;
}
