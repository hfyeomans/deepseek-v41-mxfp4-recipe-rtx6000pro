#include "kt-kernel/cpu_backend/decode_pair.h"
#include <cassert>
#include <cstdint>
#include <vector>

int main() {
  int64_t ids[2][24];
  uint16_t output[2][8];
  for (int width : {1,2,3,4}) {
    for (bool skip : {false,true}) {
      for (bool prior : {false,true}) {
        DecodePair pair{ids[0], ids[1], output[0], output[1], 6*width, sizeof output[0], prior, skip};
        for (int mask : {3,0,1,2,0,3}) {
          for (int i : {0,1}) {
            std::fill_n(ids[i], 24, -1);
            if (mask & (1<<i)) ids[i][6*width-1] = 0;
            if (width < 4) ids[i][6*width] = 7;
            std::fill_n(output[i], 8, 77);
          }
          std::vector<int> submitted;
          auto pending = pair.run([&](int i){submitted.push_back(i);});
          std::vector<int> expected;
          if (!skip || (mask&1)) expected.push_back(0);
          if (!skip || (mask&2)) expected.push_back(1);
          assert(submitted == expected);
          assert(pending == (!skip || bool(mask&2)));
          for (int j=0;j<8;++j) {
            assert(output[0][j] == ((prior || !skip || (mask&1)) ? 77 : 0));
            assert(output[1][j] == ((!skip || (mask&2)) ? 77 : 0));
          }
        }
      }
    }
  }
}
