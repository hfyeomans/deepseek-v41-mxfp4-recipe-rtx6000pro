#!/usr/bin/env bash
# Check the actual KT decoder without linking the full extension. Requires AVX512 BF16 + BW.
set -euo pipefail
header=${1:?pass the KT source root}/kt-kernel/operators/amx/fp4-moe.hpp
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    echo '#include <immintrin.h>'
    echo '#include <cstdint>'
    echo '#include <cstdio>'
    sed -n '/static constexpr uint8_t fp4_bf16_lo\[/,/^  }/p' "$header"
    cat <<'CPP'
int main() {
  constexpr uint16_t magnitude[] = {0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0};
  for (int i = 0; i < 256; ++i) {
    alignas(16) uint8_t packed[16];
    alignas(64) uint16_t got[32];
    // Each byte position sees all 256 values, with different neighbors.
    for (int j = 0; j < 16; ++j) packed[j] = i + 37 * j;
    _mm512_store_si512(got, mxfp4_to_bf16_32(_mm_load_si128((__m128i*)packed)));
    for (int j = 0; j < 32; ++j) {
      int code = (packed[j / 2] >> (4 * (j % 2))) & 15;
      int expected = magnitude[code & 7] | ((code & 8) << 12);
      if (got[j] != expected) {
        printf("lane %d, code %x: expected %04x, got %04x\n", j, code, expected, got[j]);
        return 1;
      }
    }
  }
  puts("8192 BF16 lane checks passed");
}
CPP
} | g++ -O3 -mavx512bf16 -mavx512bw -x c++ -o "$tmp/check" -
"$tmp/check"
