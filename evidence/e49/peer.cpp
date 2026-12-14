// E49, three cards only. Build: g++ -O2 peer.cpp -lcudart -o peer
// Run: CUDA_DEVICE_ORDER=PCI_BUS_ID ./peer
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    constexpr int bytes = 64 << 20;
    int count;
    CHECK(cudaGetDeviceCount(&count));
    if (count != 3) return 2;
    void *src[3], *dst[3][3];
    cudaStream_t stream[3];
    for (int i = 0; i < 3; ++i) {
        CHECK(cudaSetDevice(i));
        char bus[32];
        CHECK(cudaDeviceGetPCIBusId(bus, sizeof bus, i));
        printf("%d %s\n", i, bus);
        CHECK(cudaStreamCreateWithFlags(&stream[i], cudaStreamNonBlocking));
        CHECK(cudaMalloc(&src[i], bytes));
        CHECK(cudaMemset(src[i], i + 1, bytes));
        for (int j = 0; j < 3; ++j) if (i != j) {
            CHECK(cudaDeviceEnablePeerAccess(j, 0));
            CHECK(cudaMalloc(&dst[i][j], bytes));
        }
        CHECK(cudaDeviceSynchronize());
    }
    std::vector<unsigned char> check(bytes);
    for (int d = 0; d < 3; ++d) {
        int a = (d + 1) % 3, b = (d + 2) % 3;
        for (auto senders : {std::vector<int>{a}, {b}, {a,b}}) {
            for (int n : {8192, bytes}) {
                // Small: one synchronized transfer. Large: queue both sources before waiting.
                int reps = n == bytes ? 32 : 1;
                std::vector<double> us;
                for (int t = -5; t < (reps == 1 ? 501 : 7); ++t) {
                    auto start = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r)
                        for (int s : senders)
                            CHECK(cudaMemcpyPeerAsync(dst[d][s], d, src[s], s, n, stream[s]));
                    for (int s : senders) CHECK(cudaStreamSynchronize(stream[s]));
                    auto elapsed = std::chrono::steady_clock::now() - start;
                    if (t >= 0) us.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
                }
                for (int s : senders) {
                    CHECK(cudaMemcpy(check.data(), dst[d][s], n, cudaMemcpyDeviceToHost));
                    if (!std::all_of(check.begin(), check.begin()+n, [s](auto v){return v == s+1;})) return 3;
                    printf("%d ", s);
                }
                std::sort(us.begin(), us.end());
                double median = us[us.size()/2];
                printf("-> %d %d bytes: %.2f %s\n", d, n,
                       reps == 1 ? median : double(n)*reps*senders.size()/median/1000,
                       reps == 1 ? "us" : "GB/s");
            }
        }
    }
}
