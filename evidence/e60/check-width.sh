#!/usr/bin/env bash
# Compile KT's dispatch and inner loops with one group, five output rows and
# counters on the two lookups. No timings or changes to the serving build.
set -euo pipefail
header=${1:?pass the patched KT source root}/kt-kernel/operators/amx/fp4-moe.hpp
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    cat <<'CPP'
#include <immintrin.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
int shuffles, words, natural;
#define _mm_shuffle_epi8(a,b) (++shuffles, _mm_shuffle_epi8(a,b))
#define _mm512_permutexvar_epi16(a,b) (++words, _mm512_permutexvar_epi16(a,b))
CPP
    sed -n '/^namespace amx {/,/^  \/\/ BufferA records/p' "$header"
    cat <<'CPP'
  struct BufferA {
    bool natural_order = false;
    __m512bh a[5]{};
    __m512bh* get_submat(int,int,int i,int) { return a+i; }
  };
  struct BufferB {
    __m128i w[5]{};
    float one = 1;
    __m128i* get_submat(int,int,int i,int) { return w+i; }
    float* get_scale(int,int,int,int) { return &one; }
  };
  struct BufferC {
    float out[5][5]{};
    float* get_submat(int,int,int i,int) { return out[i]; }
  };
  static void fp4_mat_vec_kgroup_natural(int,int,BufferA*,BufferB*,BufferC*,int,int) { ++natural; }
CPP
    sed -n '/^  .*static inline void reduce4(/,/^  }/p; /^  \/\/ mat-vec:/,/^  }/p; /^  \/\/ mat-mat:/,/^}  \/\/ namespace amx/p' "$header"
    cat <<'CPP'
using K = amx::GemmKernel224MXFP4SmallKGroup;
struct Trial {
  struct { int expert_num=165, num_experts_per_tok=6, hidden_size=32, intermediate_size=5;
           struct { int group_size=32; } quant_config; } config_;
  int m_local_num_[1];
  std::shared_ptr<K::BufferA> gate_up_ba_[1], down_ba_[1];
  std::shared_ptr<K::BufferB> gate_bb_[1], up_bb_[1], down_bb_[1];
  std::shared_ptr<K::BufferC> gate_bc_[1], up_bc_[1], down_bc_[1];
CPP
    sed -n '/^  void do_gate_up_gemm(/,/^  }/p; /^  void do_down_gemm(/,/^  }/p' "$header"
    cat <<'CPP'
};
template <bool ordered>
void check_lanes() {
  constexpr uint16_t magnitude[] = {0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0};
  for (int i=0; i<256; ++i) {
    alignas(16) uint8_t packed[16];
    alignas(64) uint16_t got[32];
    for (int j=0; j<16; ++j) packed[j] = i + 37*j;
    K::Weight<ordered> w(_mm_load_si128((__m128i*)packed));
    _mm512_store_si512(got, (__m512i)w.d);
    for (int j=0; j<32; ++j) {
      int code = (packed[j/2] >> (4*(j%2))) & 15;
      assert(got[j] == (magnitude[code & 7] | ((code & 8) << 12)));
    }
  }
}
int main() {
  check_lanes<false>();
  check_lanes<true>();
  puts("8192 BF16 lane checks passed per unpacker");
  Trial t;
  auto a = t.gate_up_ba_[0] = t.down_ba_[0] = std::make_shared<K::BufferA>();
  auto b = t.gate_bb_[0] = t.up_bb_[0] = t.down_bb_[0] = std::make_shared<K::BufferB>();
  auto c = t.gate_bc_[0] = t.up_bc_[0] = t.down_bc_[0] = std::make_shared<K::BufferC>();
  for (auto& w : b->w) w = _mm_set1_epi8(0x42); // +1, +2, repeated 16 times
  for (auto& x : a->a) x = (__m512bh)_mm512_set1_epi16(0x3f80);
  for (int width : {1, 2, 3, 4, 5, 110, 111}) {
    for (int m : {1, std::min(width, 5)}) {
      t.m_local_num_[0] = m;
      a->natural_order = width == 1;
      for (int op=0; op<3; ++op) {
        shuffles = words = natural = 0;
        for (auto& row : c->out) std::fill_n(row, 5, -1.f);
        if (op < 2) t.do_gate_up_gemm(op, 0, 0, 1, width);
        else {
          std::swap(t.config_.hidden_size, t.config_.intermediate_size);
          t.do_down_gemm(0, 0, 1, width);
          std::swap(t.config_.hidden_size, t.config_.intermediate_size);
        }
        if (width == 1) { assert(natural == 1 && !words && !shuffles); continue; }
        for (int i=0; i<m; ++i) for (float x : c->out[i]) assert(x == 48);
        if (natural || (width <= 4 ? (!shuffles || words) : (shuffles || !words))) {
          printf("wrong unpacker: width=%d m=%d op=%d shuffles=%d words=%d\n", width, m, op, shuffles, words);
          return 1;
        }
      }
    }
  }
  puts("Gate, up and down dispatch passed at widths 1–5, 110 and 111");
}
CPP
} | g++ -std=c++17 -O2 -mavx512bf16 -mavx512bw -mfma -x c++ -o "$tmp/check" -
"$tmp/check"
