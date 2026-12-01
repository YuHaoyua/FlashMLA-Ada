// Dense BF16 or FP16 operands, FP32 accumulation. Compile with nvcc -std=c++17 -O3 -arch=sm_89.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#define CUDA(call) do { auto e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

constexpr int threads = 512, chains = 8, iterations = 16384;
struct Observation { unsigned sm; unsigned long long cycles, ns; float checksum; };

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

template<bool bf16>
__global__ void benchmark(Observation *out, unsigned a, unsigned b) {
    float accum[chains][4] = {};
    __syncthreads();
    auto t0 = global_ns();
    unsigned long long c0 = clock64();
    for (int i = 0; i < iterations; ++i) {
        #pragma unroll
        for (int k = 0; k < chains; ++k) {
            if constexpr (bf16) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"
                             : "+f"(accum[k][0]), "+f"(accum[k][1]), "+f"(accum[k][2]), "+f"(accum[k][3])
                             : "r"(a), "r"(b));
            } else {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"
                             : "+f"(accum[k][0]), "+f"(accum[k][1]), "+f"(accum[k][2]), "+f"(accum[k][3])
                             : "r"(a), "r"(b));
            }
        }
    }
    __syncthreads();
    unsigned long long c1 = clock64();
    auto t1 = global_ns();
    if (!threadIdx.x) {
        float sum = 0;
        for (int k = 0; k < chains; ++k)
            for (int j = 0; j < 4; ++j) sum += accum[k][j];
        unsigned sm;
        asm("mov.u32 %0, %%smid;" : "=r"(sm));
        out[blockIdx.x] = {sm, c1 - c0, t1 - t0, sum};
    }
}

int main(int argc, char **argv) {
    bool bf16 = argc == 1 || (argc == 2 && std::strcmp(argv[1], "bf16") == 0);
    if (!bf16 && (argc != 2 || std::strcmp(argv[1], "fp16") != 0)) return 2;
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 8 || prop.minor != 9) return 2;
    int blocks = prop.multiProcessorCount;
    // Reserve more than half the opt-in shared memory per SM for one resident CTA per SM.
    int shared_bytes = prop.sharedMemPerMultiprocessor / 2 + 1024;
    CUDA(cudaFuncSetAttribute(bf16 ? benchmark<true> : benchmark<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    Observation *dev;
    CUDA(cudaMalloc(&dev, blocks * sizeof(Observation)));
    std::vector<Observation> obs(blocks);
    cudaEvent_t begin, end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    auto launch = [&]() {
        if (bf16) benchmark<true><<<blocks, threads, shared_bytes>>>(dev, 0x3d003d00, 0x3d003d00);
        else benchmark<false><<<blocks, threads, shared_bytes>>>(dev, 0x28002800, 0x28002800);
    };
    for (int warm = 0; warm < 640; ++warm) launch();
    CUDA(cudaDeviceSynchronize());
    std::puts("trial,sm,cycles,global_ns,flop_per_sm,event_ms");
    constexpr long long work = 2LL * 16 * 8 * 16 * (threads / 32) * chains * iterations;
    for (int trial = 0; trial < 30; ++trial) {
        CUDA(cudaEventRecord(begin));
        launch();
        CUDA(cudaEventRecord(end));
        CUDA(cudaEventSynchronize(end));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, begin, end));
        CUDA(cudaMemcpy(obs.data(), dev, blocks * sizeof(Observation), cudaMemcpyDeviceToHost));
        std::set<unsigned> seen;
        for (const auto &v : obs) {
            if (v.checksum != chains * 4 * iterations * 16 * .03125f * .03125f ||
                !v.cycles || !v.ns || !seen.insert(v.sm).second) return 3;
            std::printf("%d,%u,%llu,%llu,%lld,%.7f\n", trial, v.sm, v.cycles, v.ns, work, ms);
        }
    }
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(dev));
}
